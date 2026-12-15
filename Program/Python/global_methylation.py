import argparse
import glob
import gzip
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
output_columns = ["Sample", "Chromosome", "Start", "End", "Beta", "Depth"]
compress_level = 6


def cell_name(filename: str) -> str:
    return re.sub(pattern=r"\.allc\..*$", repl="", string=os.path.basename(p=filename))


def convert_cell(filename: str) -> typing.Dict[str, typing.Any]:
    data = pandas.read_csv(filepath_or_buffer=filename, sep="\t", header=None, names=allc_columns, usecols=["chromosome", "position", "context", "mc", "cov"], dtype={"chromosome": str, "position": numpy.int64, "context": str, "mc": numpy.int64, "cov": numpy.int64})
    is_cg = data["context"].str.startswith(pat="CG").to_numpy()
    data = data.loc[is_cg]
    mc = data["mc"].to_numpy()
    cov = data["cov"].to_numpy()
    assert ((cov > 0) & (mc >= 0) & (mc <= cov)).all(), f"{filename}: invalid mc or cov!!"

    sample = cell_name(filename=filename)
    output_data = pandas.DataFrame(data={"Sample": sample, "Chromosome": data["chromosome"].to_numpy(), "Start": data["position"].to_numpy() - 1, "End": data["position"].to_numpy(), "Beta": mc / cov, "Depth": cov})
    text = output_data.to_csv(path_or_buf=None, sep="\t", index=False, header=False, float_format="%.6g")
    return {"Sample": sample, "member": gzip.compress(data=text.encode(encoding="utf-8"), compresslevel=compress_level, mtime=0), "rows": len(output_data), "mc": int(mc.sum()), "depth": int(cov.sum()), "non_cg_rows": int((~is_cg).sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input directories with per-cell ALLC files (one directory per individual)", type=str, nargs="+")
    parser.add_argument("output", help="Output TSV.gz file", type=str)
    parser.add_argument("--names", help="Individual (mouse) names in the same order as input", type=str, nargs="+", required=True)
    parser.add_argument("--cpus", help="Number of CPUs", type=int, default=1)

    args = parser.parse_args()

    step00.check_suffix(filename=args.output, suffixes={".tsv.gz"})
    step00.check_cpus(cpus=args.cpus)
    assert (len(args.input) == len(args.names)), f"{len(args.input)} inputs vs {len(args.names)} names!!"
    assert (len(set(args.names)) == len(args.names)), f"Duplicated names: {args.names}!!"

    notebook = notebook_pdf.Notebook(title="CpG methylation per cell", script=__file__, packages=("numpy", "pandas"))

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

        samples = [cell_name(filename=file) for file in files]
        assert (len(set(samples)) == len(samples)), "Duplicated cells!!"

    with notebook.cell(title="Write CpG table", note="One row per CG-context ALLC row (a CpG cytosine on one strand). Sample: cell name. Start and End: 0-based half-open (BED), so Start = ALLC position - 1 and End = ALLC position. Beta = mc / cov of that row (written with 6 significant digits). Depth = cov. Cells are written in --names order, files sorted by name within each individual, rows in ALLC order. Each cell is one gzip member; the concatenated members form one valid gzip file."):
        partial = f"{args.output}.partial"
        summary_rows: typing.List[typing.Dict[str, typing.Any]] = list()
        with open(file=partial, mode="wb") as writer, multiprocessing.Pool(processes=args.cpus) as pool:
            writer.write(gzip.compress(data=("\t".join(output_columns) + "\n").encode(encoding="utf-8"), compresslevel=compress_level, mtime=0))
            for result in tqdm.tqdm(iterable=pool.imap(func=convert_cell, iterable=files, chunksize=1), total=len(files), postfix=step00.main_file()):
                writer.write(result.pop("member"))
                summary_rows.append(result)
        os.replace(src=partial, dst=args.output)

        summary_data = pandas.DataFrame(data=summary_rows)
        summary_data.insert(loc=1, column=step00.sample_column, value=individuals)
        assert (summary_data["Sample"].tolist() == samples), "Cell order changed!!"
        summary_data["pooled_beta"] = summary_data["mc"] / summary_data["depth"]
        print("Rows written:", int(summary_data["rows"].sum()), "/ Non-CG rows dropped:", int(summary_data["non_cg_rows"].sum()))
        print("Output size (GiB):", round(number=os.path.getsize(filename=args.output) / 1024 ** 3, ndigits=3))

    with notebook.cell(title="Summary per individual", note="Per-cell statistics of the rows written; pooled_beta = sum(mc) / sum(Depth) over all rows of a cell."):
        print(summary_data.groupby(by=step00.sample_column, sort=False)[["rows", "depth", "pooled_beta"]].describe().T)

    with notebook.cell(title="Read back with pandas"):
        print(pandas.read_csv(filepath_or_buffer=args.output, sep="\t", nrows=10))

    notebook.write_pdf(path=args.output)
