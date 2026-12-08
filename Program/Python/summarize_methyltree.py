import argparse
import typing

import anndata
import pandas
import tqdm

import notebook_pdf
import step00

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input MethylTree H5AD files from run_methyltree.py", type=str, nargs="+")
    parser.add_argument("output", help="Output TSV(.gz) file", type=str)

    args = parser.parse_args()

    step00.check_suffixes(filenames=args.input, suffixes={".h5ad"})
    step00.check_suffix(filename=args.output, suffixes={".tsv", ".tsv.gz"})

    notebook = notebook_pdf.Notebook(title="Summarize MethylTree", script=__file__, packages=("anndata", "pandas"))

    with notebook.cell(title="Read MethylTree results"):
        rows: typing.List[typing.Dict[str, typing.Any]] = list()
        for file in tqdm.tqdm(iterable=args.input, postfix=step00.main_file()):
            for adata in step00.split_methyltree(adata=anndata.read_h5ad(filename=file)):
                accuracy_data = adata.uns["accuracy_table"]
                row = {"File": file.split(sep="/")[-1]} | dict(adata.uns["parameters"]) | {"n_clones": len(accuracy_data), "n_clonal_cells": int(accuracy_data["clone_size"].sum())} | dict(adata.uns["accuracy"])
                rows.append(row)

    with notebook.cell(title="Summary table"):
        output_data = pandas.DataFrame(data=rows).sort_values(by=["Individual", "exclude"])
        print(output_data)

    with notebook.cell(title="Save"):
        output_data.to_csv(path_or_buf=args.output, sep="\t", index=False)

    notebook.write_pdf(path=args.output)
