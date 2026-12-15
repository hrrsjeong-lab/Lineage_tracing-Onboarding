import argparse
import glob
import multiprocessing
import os
import re
import typing

import numpy
import pandas
import tqdm

import notebook_pdf
import step00

allc_columns = ["chromosome", "position", "strand", "context", "mc", "cov", "methylated"]
cell_pattern = r"^(?P<Run>\d+)-(?P<Project>[^_]+_\d+)_(?P<Plate>Plate-\d+)-(?P<Well>Z\d+)-(?P<Barcode>[ACGTN]+)_(?P<Index8>[ACGTN]+)$"
group_list = ["autosome", "chrX", "chrY", "chrM", "other"]
named_chromosomes = {"chrX", "chrY", "chrM"}
measure_list = ["rows", "mc", "cov", "beta"]


def cell_name(filename: str) -> str:
    return re.sub(pattern=r"\.allc\..*$", repl="", string=os.path.basename(p=filename))


def chromosome_group(chromosome: str) -> str:
    if re.fullmatch(pattern=r"chr\d+", string=chromosome):
        return "autosome"
    if chromosome in named_chromosomes:
        return chromosome
    return "other"


def read_cell(filename: str) -> typing.Dict[str, typing.Any]:
    data = pandas.read_csv(filepath_or_buffer=filename, sep="\t", header=None, names=allc_columns, usecols=["chromosome", "context", "mc", "cov"], dtype={"chromosome": str, "context": str, "mc": numpy.int64, "cov": numpy.int64})
    is_cg = data["context"].str.startswith(pat="CG").to_numpy()
    mc = data["mc"].to_numpy()[is_cg]
    cov = data["cov"].to_numpy()[is_cg]
    assert ((cov > 0) & (mc >= 0) & (mc <= cov)).all(), f"{filename}: invalid mc or cov!!"

    chromosomes = pandas.Categorical(values=data["chromosome"].to_numpy()[is_cg])
    category_groups = numpy.asarray(a=[group_list.index(chromosome_group(chromosome=chromosome)) for chromosome in chromosomes.categories], dtype=numpy.int64)
    groups = category_groups[chromosomes.codes] if len(category_groups) else numpy.zeros(shape=0, dtype=numpy.int64)

    row: typing.Dict[str, typing.Any] = {"Cell": cell_name(filename=filename)}
    sums = {"rows": numpy.bincount(groups, minlength=len(group_list)), "mc": numpy.bincount(groups, weights=mc, minlength=len(group_list)), "cov": numpy.bincount(groups, weights=cov, minlength=len(group_list))}
    for index, group in enumerate(iterable=group_list + ["total"]):
        values = {measure: int(sums[measure][index] if (group != "total") else sums[measure].sum()) for measure in sums}
        values["beta"] = (values["mc"] / values["cov"]) if (values["cov"] > 0) else numpy.nan
        row.update({f"{group}_{measure}": values[measure] for measure in measure_list})
    row["n_non_cg_rows"] = int((~is_cg).sum())
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input directories with per-cell ALLC files (one directory per individual)", type=str, nargs="+")
    parser.add_argument("output", help="Output TSV(.gz) file", type=str)
    parser.add_argument("--names", help="Individual (mouse) names in the same order as input", type=str, nargs="+", required=True)
    parser.add_argument("--cpus", help="Number of CPUs", type=int, default=1)

    args = parser.parse_args()

    step00.check_suffix(filename=args.output, suffixes={".tsv", ".tsv.gz"})
    step00.check_cpus(cpus=args.cpus)
    assert (len(args.input) == len(args.names)), f"{len(args.input)} inputs vs {len(args.names)} names!!"
    assert (len(set(args.names)) == len(args.names)), f"Duplicated names: {args.names}!!"

    notebook = notebook_pdf.Notebook(title="Global methylation per cell", script=__file__, packages=("numpy", "pandas"))

    with notebook.cell(title="List ALLC files"):
        files: typing.List[str] = list()
        individuals: typing.List[str] = list()
        for directory, name in zip(args.input, args.names):
            individual_files = sorted(glob.glob(pathname=f"{directory}/*.allc.*.tsv.gz"))
            assert individual_files, f"{name}: no ALLC file in {directory}!!"
            files.extend(individual_files)
            individuals.extend([name] * len(individual_files))
            print(name, len(individual_files), "cells:", directory)
        print("Total cells:", len(files), "/ CPUs:", args.cpus)

    with notebook.cell(title="Read ALLC per cell", note="beta = sum(mc) / sum(cov) over CG-context rows of each ALLC file, on a 0-1 scale. rows: ALLC rows (CpG positions per strand), mc: methylated calls, cov: all calls. autosome: chromosomes named chr followed by digits; other: unplaced or unlocalized contigs; total: all CG-context rows. n_cpg_calls in Step 01 Mice.h5ad equals autosome_cov + chrX_cov + chrY_cov + chrM_cov."):
        with multiprocessing.Pool(processes=args.cpus) as pool:
            rows = list(tqdm.tqdm(iterable=pool.imap(func=read_cell, iterable=files, chunksize=4), total=len(files), postfix=step00.main_file()))

        output_data = pandas.DataFrame(data=rows)
        output_data.insert(loc=1, column=step00.sample_column, value=individuals)
        assert (not output_data["Cell"].duplicated().any()), "Duplicated cells!!"

        cell_data = output_data["Cell"].str.extract(pat=cell_pattern)
        print("Cells with unparsed names:", int(cell_data.isna().any(axis=1).sum()))
        output_data = pandas.concat(objs=[output_data.iloc[:, :2], cell_data, output_data.iloc[:, 2:]], axis=1)
        print("Non-CG rows (dropped):", int(output_data["n_non_cg_rows"].sum()))
        print(output_data)

    with notebook.cell(title="Summary per individual"):
        print(output_data.groupby(by=step00.sample_column, sort=False)[[f"{group}_beta" for group in group_list + ["total"]]].describe().T)
        print(output_data.groupby(by=step00.sample_column, sort=False)[[f"{group}_cov" for group in group_list + ["total"]]].median().T)

    with notebook.cell(title="Save"):
        output_data.to_csv(path_or_buf=args.output, sep="\t", index=False)

    notebook.write_pdf(path=args.output)
