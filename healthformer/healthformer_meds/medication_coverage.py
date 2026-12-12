# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-history, occurrence-weighted medication attribute and combination coverage."""

from collections import Counter
from pathlib import Path

from .adapter import Adapter
from .medication import (DRUG_NAME_PREFIX, ORDER_FIELDS, decode_drug_name, decode_order,
                         encode_drug_name, encode_drug_name_value, encode_order)
from .prepare import _load_tokenizer


def ratio(n,d):return n/d if d else None


def summarize_coverage(counts_by_split, training_categories):
    """Count unseen tuples separately from unseen individual attribute values.

    Missing values are explicit tuple members but never reported as observed
    attributes. OOV recombinations must have only train-seen field values,
    including the same missingness patterns for each field.
    """
    training=set(training_categories)
    decoded={c:decode_order(c) for c in training}
    if any(value is None for value in decoded.values()):
        raise ValueError('Coverage requires a joint medication-order vocabulary')
    fields={f:{v[f] for v in decoded.values()} for f in ORDER_FIELDS}
    drug_product={(v['drug'],v['ndc']) for v in decoded.values()}
    result={}
    for split,counts in counts_by_split.items():
        events=sum(counts.values());unknown_events=unknown_unique=recombination_events=0
        missing=Counter();unseen=Counter();legacy_oov=0;complete_unknown=complete_events=0
        for category,count in counts.items():
            values=decoded.get(category) or decode_order(category)
            all_present=all(values[f] is not None for f in ORDER_FIELDS)
            if all_present:complete_events+=count
            for field in ORDER_FIELDS:
                if values[field] is None:missing[field]+=count
                elif values[field] not in fields[field]:unseen[field]+=count
            if (values['drug'],values['ndc']) not in drug_product:legacy_oov+=count
            if category not in training:
                unknown_events+=count;unknown_unique+=1
                if all_present:complete_unknown+=count
                if all(values[f] in fields[f] for f in ORDER_FIELDS):
                    recombination_events+=count
        result[split]={
            'events':events,'unique_combinations':len(counts),
            'oov_events':unknown_events,'oov_event_rate':ratio(unknown_events,events),
            'oov_unique_combinations':unknown_unique,'oov_unique_rate':ratio(unknown_unique,len(counts)),
            'oov_recombination_events':recombination_events,
            'oov_recombination_fraction':ratio(recombination_events,unknown_events),
            'unseen_drug_product_events':legacy_oov,'unseen_drug_product_event_rate':ratio(legacy_oov,events),
            'all_attributes_present_events':complete_events,
            'all_attributes_present_rate':ratio(complete_events,events),
            'complete_order_oov_events':complete_unknown,
            'complete_order_oov_rate':ratio(complete_unknown,complete_events),
            'attributes':{f:{'present_events':events-missing[f],
                'present_rate':ratio(events-missing[f],events),'missing_events':missing[f],
                'unseen_value_events':unseen[f],
                'unseen_value_rate_among_present':ratio(unseen[f],events-missing[f]),
                'train_distinct_present_values':len(fields[f]-{None})} for f in ORDER_FIELDS},
        }
    return result


def collect_counts(meds, representation="order"):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    meds=Path(meds)
    counts={split:Counter() for split in ('train','tuning','held_out')}
    if representation not in {'order','drug_name'}:raise ValueError('Invalid medication representation')
    columns=['code'] if representation=='drug_name' else ['code','dose_val_rx','dose_unit_rx','route','frequency']
    encode=encode_drug_name if representation=='drug_name' else encode_order
    assignments=pq.read_table(meds/'metadata/subject_splits.parquet').to_pydict()
    split_subjects={split:pa.array([sid for sid,label in zip(assignments['subject_id'],assignments['split'],strict=True) if label==split],type=pa.int64()) for split in counts}
    for split in counts:
        for i,path in enumerate(sorted((meds/'data'/split).rglob('*.parquet'))):
            # Like preparation, read the medication columns a shard has and treat absent ones as missing.
            names=set(pq.read_schema(path).names)
            table=pq.read_table(path,columns=['subject_id',*[c for c in columns if c in names]])
            for column in columns:
                if column not in names:table=table.append_column(column,pa.nulls(table.num_rows,pa.string()))
            table=table.filter(pc.starts_with(table['code'],'MEDICATION//START//'))
            if table.num_rows and not pc.all(pc.is_in(table['subject_id'],value_set=split_subjects[split])).as_py():
                raise ValueError('Shard and authoritative subject split disagree')
            table=table.drop(['subject_id'])
            table=table.append_column('_count',pc.cast(pc.is_valid(table['code']),'int64'))
            groups=table.group_by(columns).aggregate([('_count','sum')])
            for row in groups.to_pylist():
                counts[split][encode(row)]+=row['_count_sum']
            if i%20==0:print(f'COVERAGE split={split} shards={i+1} events={sum(counts[split].values())}',flush=True)
    return counts


def training_support(counts):
    bins={name:{'combinations':0,'events':0} for name in ('1','2-4','5-9','10-99','100+')}
    for n in counts.values():
        bucket='1' if n==1 else '2-4' if n<5 else '5-9' if n<10 else '10-99' if n<100 else '100+'
        bins[bucket]['combinations']+=1
        bins[bucket]['events']+=n
    return bins


def audit(meds,adapter_path,tokenizer_path,counts_cache=None):
    if counts_cache is not None:
        raise ValueError('Reusable coverage caches are unsupported; omit counts_cache to recompute current source counts')
    meds,adapter_path,tokenizer_path=map(Path,(meds,adapter_path,tokenizer_path))
    adapter=Adapter.load(adapter_path)
    tokenizer=_load_tokenizer(tokenizer_path,adapter,adapter_path,'train')
    modality=next(m for m in tokenizer.modalities if m.name=='medication')
    rule=adapter.resolve('MEDICATION//START//')
    encoding=rule.category_encoding if rule is not None else None
    if encoding not in {'medication_order_v1','medication_drug_name_v1'}:
        raise ValueError('Medication coverage audit requires the MEDICATION//START// rule to set '
                         'category_encoding to medication_order_v1 or medication_drug_name_v1')
    name_only=encoding=='medication_drug_name_v1'
    counts=collect_counts(meds,'drug_name' if name_only else 'order')
    if name_only:
        counts=project_order_counts_to_drug_names(counts)
    if set(counts['train'])!=set(modality.categories):
        raise ValueError('Training medication categories disagree with fitted tokenizer')
    if name_only:
        return {'schema':'healthformer.medication_drug_name_coverage.v1',
                'scope':'all medication start events in full histories, before sequence truncation',
                'tokenizer_fit_split':'train','training_drug_names':sum(decode_drug_name(c) is not None for c in modality.categories),
                'training_categories_including_missing':len(modality.categories),
                'vocabulary_size':tokenizer.vocabulary_size,
                'training_name_support':training_support({c:n for c,n in counts['train'].items() if decode_drug_name(c) is not None}),
                'missing_name_policy':'explicit null category; reported separately, never counted as named coverage',
                'name_normalization':'trimmed recorded names; no ingredient or synonym crosswalk',
                'data':str(meds.resolve()),'tokenizer':str(tokenizer_path.resolve()),
                'splits':summarize_drug_name_coverage(counts,modality.categories)}
    return {'schema':'healthformer.medication_order_coverage.v1',
            'scope':'all medication start events in full histories, before sequence truncation',
            'tokenizer_fit_split':'train','training_combinations':len(modality.categories),
            'vocabulary_size':tokenizer.vocabulary_size,
            'training_combination_support':training_support(counts['train']),
            'missing_attribute_policy':'null tuple members; excluded from per-attribute observed counts',
            'presence_is_not_clinical_validity':True,
            'oov_recombination_definition':'unseen whole tuple with each field value (including null) seen in training',
            'data':str(meds.resolve()),'tokenizer':str(tokenizer_path.resolve()),
            'splits':summarize_coverage(counts,modality.categories)}


def project_order_counts_to_drug_names(counts):
    result={split:Counter() for split in counts}
    for split,counter in counts.items():
        for category,n in counter.items():
            if category.startswith(DRUG_NAME_PREFIX):
                name_category=category
            else:
                order=decode_order(category)
                if order is None:raise ValueError('Unsupported medication count cache category')
                name_category=encode_drug_name_value(order['drug'])
            result[split][name_category]+=n
    return result


def summarize_drug_name_coverage(counts,training_categories):
    training={decode_drug_name(c) for c in training_categories}-{None}
    output={}
    for split,counter in counts.items():
        names={decode_drug_name(c):n for c,n in counter.items()}
        missing=names.pop(None,0);present=sum(names.values());total=present+missing
        unseen={name:n for name,n in names.items() if name not in training}
        oov=sum(unseen.values())
        output[split]={'events':total,'present_name_events':present,
            'name_present_rate':ratio(present,total),'missing_name_events':missing,
            'missing_name_rate':ratio(missing,total),'unique_present_names':len(names),
            'oov_unique_names':len(unseen),'oov_unique_name_rate':ratio(len(unseen),len(names)),
            'oov_events':oov,'oov_event_rate_all_events':ratio(oov,total),
            'oov_event_rate_present_names':ratio(oov,present),
            'known_named_events':present-oov,'known_name_coverage_all_events':ratio(present-oov,total),
            'known_name_coverage_present_names':ratio(present-oov,present)}
    return output
