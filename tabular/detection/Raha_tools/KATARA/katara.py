# -*- coding: utf-8 -*-
"""KATARA knowledge-base violation detector for Raha."""


def load_file(domain_specific_file, domain_specific_types, rel2sub2obj):
    for line in domain_specific_file:
        splits = line.rstrip("\r\n").split("\t")
        if len(splits) < 3:
            continue

        s, rel, o = splits[0], splits[1], splits[2]
        domain_specific_types.add(s)

        if rel in rel2sub2obj:
            rel2sub2obj[rel][s] = o
        else:
            rel2sub2obj[rel] = {s: o}


def domain_spec_col_type(data, col, domain_specific_types, col_2_errors_repair, type_coverage, ignore_null):
    if not data:
        return
    values = [row[col] for row in data]
    lowercase_types = {domain_type.lower() for domain_type in domain_specific_types}

    count = 0
    tempdict = {}
    for index, value in enumerate(values):
        val_lower = value.lower()
        if val_lower in lowercase_types:
            if ignore_null or val_lower != "":
                count += 1
        else:
            tempdict[(index, col)] = ""

    coverage = count / len(values)
    if coverage > type_coverage:
        col_2_errors_repair.update(tempdict)


def domain_spec_colpair(data, i, j, rel2sub2obj, col_2_errors_repair, pair_coverage, ignore_null):
    if not data:
        return
    n_rows = len(data)
    for rel, mapping in rel2sub2obj.items():
        count = 0
        back_count = 0
        tempdict = {}
        backdict = {}
        for index, row in enumerate(data):
            coli = row[i]
            colj = row[j]
            if coli in mapping:
                if colj == mapping[coli]:
                    if ignore_null or coli != "":
                        count += 1
                else:
                    tempdict[(index, j)] = mapping[coli]
            if colj in mapping:
                if coli == mapping[colj]:
                    if ignore_null or colj != "":
                        back_count += 1
                else:
                    backdict[(index, i)] = mapping[colj]

        if (count / n_rows) >= pair_coverage:
            col_2_errors_repair.update(tempdict)
        if (back_count / n_rows) >= pair_coverage:
            col_2_errors_repair.update(backdict)


def run(data, domain_specific_file_path, type_coverage=0.2, pair_coverage=0.15, ignore_null=True):
    rows = data.dataframe.to_numpy().tolist() if hasattr(data, "dataframe") else data
    if not rows or not rows[0]:
        return {}

    domain_specific_types = set()
    rel2sub2obj = {}
    col_2_errors_repair = {}

    with open(domain_specific_file_path, "r", encoding="utf-8", errors="replace") as f:
        load_file(f, domain_specific_types, rel2sub2obj)

    n_cols = len(rows[0])
    for col in range(n_cols):
        domain_spec_col_type(rows, col, domain_specific_types, col_2_errors_repair, type_coverage, ignore_null)

    for i in range(n_cols):
        for j in range(n_cols - 1, i, -1):
            domain_spec_colpair(rows, i, j, rel2sub2obj, col_2_errors_repair, pair_coverage, ignore_null)

    return col_2_errors_repair
