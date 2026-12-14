import argparse
import typing

import anndata
import numpy
import pandas
import tqdm

import notebook_pdf
import step00


def pair_summary(adata: anndata.AnnData) -> typing.Dict[str, typing.Any]:
    upper = numpy.triu_indices(n=adata.n_obs, k=1)
    shared_sites = numpy.asarray(a=adata.obsm["X_shared_sites"])[upper]
    similarity = numpy.asarray(a=adata.obsm["X_similarity"])[upper]
    return {"n_pairs": len(shared_sites), "median_shared_regions": float(numpy.median(a=shared_sites)), "min_shared_regions": float(numpy.min(a=shared_sites)), "median_similarity": float(numpy.median(a=similarity))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input MethylTree H5AD files from run_methyltree.py", type=str, nargs="+")
    parser.add_argument("output", help="Output TSV(.gz) file", type=str)

    args = parser.parse_args()

    step00.check_suffixes(filenames=args.input, suffixes={".h5ad"})
    step00.check_suffix(filename=args.output, suffixes={".tsv", ".tsv.gz"})

    notebook = notebook_pdf.Notebook(title="Summarize MethylTree", script=__file__, packages=("anndata", "numpy", "pandas"))

    with notebook.cell(title="Read MethylTree results", note="With clone truth, each row holds the MethylTree accuracy. Without clone truth (clone 'none'), each row holds cell-pair statistics over the upper triangle instead: shared covered regions and corrected similarity."):
        rows: typing.List[typing.Dict[str, typing.Any]] = list()
        for file in tqdm.tqdm(iterable=args.input, postfix=step00.main_file()):
            for adata in step00.split_methyltree(adata=anndata.read_h5ad(filename=file)):
                row = {"File": file.split(sep="/")[-1]} | dict(adata.uns["parameters"])
                if "accuracy_table" in adata.uns:
                    accuracy_data = adata.uns["accuracy_table"]
                    row = row | {"n_clones": len(accuracy_data), "n_clonal_cells": int(accuracy_data["clone_size"].sum())} | dict(adata.uns["accuracy"])
                else:
                    row = row | pair_summary(adata=adata)
                rows.append(row)

    with notebook.cell(title="Summary table"):
        output_data = pandas.DataFrame(data=rows).sort_values(by=["Individual", "exclude"])
        print(output_data)

    with notebook.cell(title="Save"):
        output_data.to_csv(path_or_buf=args.output, sep="\t", index=False)

    notebook.write_pdf(path=args.output)
