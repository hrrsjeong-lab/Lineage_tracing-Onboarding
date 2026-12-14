import argparse
import random
import re
import tempfile
import typing

import anndata
import biotite.sequence.phylo
import ete3
import methyltree
import numpy
import pandas
import tqdm

import notebook_pdf
import step00

no_clone = "none"


def region_chromosome(region: str) -> str:
    return re.split(pattern=r"[:_]", string=region, maxsplit=1)[0]


def correlation_fast(matrix: numpy.ndarray, chunk: int = 50000) -> typing.Tuple[numpy.ndarray, numpy.ndarray]:
    means = numpy.nanmean(a=matrix, axis=1, dtype=numpy.float64)
    n_cells = matrix.shape[0]
    dot = numpy.zeros(shape=(n_cells, n_cells))
    norm = numpy.zeros(shape=(n_cells, n_cells))
    shared = numpy.zeros(shape=(n_cells, n_cells))

    for start in tqdm.tqdm(iterable=range(0, matrix.shape[1], chunk), leave=False, postfix=step00.main_file()):
        block = numpy.asarray(a=matrix[:, start:start + chunk], dtype=numpy.float64)
        observed = (~numpy.isnan(block)).astype(dtype=numpy.float64)
        centered = numpy.nan_to_num(x=block - means[:, numpy.newaxis], nan=0.0)
        dot += centered @ centered.T
        norm += (centered * centered) @ observed.T
        shared += observed @ observed.T

    numpy.fill_diagonal(a=shared, val=0.0)
    zero_pairs = int(((shared == 0).sum() - n_cells) // 2)
    assert (zero_pairs == 0), f"{zero_pairs} cell pairs share no covered region!!"

    similarity = dot / numpy.sqrt(norm * norm.T)
    numpy.fill_diagonal(a=similarity, val=1.0)
    return similarity, shared


def upgma_tree(similarity: numpy.ndarray) -> typing.Tuple[str, numpy.ndarray]:
    dissimilarity = numpy.max(a=similarity) - similarity
    dissimilarity = dissimilarity - numpy.min(a=dissimilarity)
    numpy.fill_diagonal(a=dissimilarity, val=0.0)
    dissimilarity = dissimilarity / numpy.max(a=dissimilarity)

    lineage_tree = biotite.sequence.phylo.upgma(distances=dissimilarity).to_newick()
    order = numpy.asarray(a=ete3.Tree(newick=lineage_tree).get_leaf_names(), dtype=int)
    return lineage_tree, order


def run_individual(adata: anndata.AnnData, individual: str, clone: str, exclude: typing.List[str], method: str, seed: int) -> anndata.AnnData:
    random.seed(a=seed)
    numpy.random.seed(seed=seed)

    adata = adata[adata.obs[step00.sample_column] == individual].copy()
    assert (adata.n_obs > 0), f"{individual} is not found!!"
    print(adata)

    covered = (~numpy.isnan(numpy.asarray(a=adata.X))).sum(axis=0)
    adata = adata[:, (covered > 0)].copy()
    print(individual, "regions covered in this individual:", adata.n_vars)

    chromosomes = adata.var_names.map(mapper=region_chromosome)
    print(pandas.Series(data=chromosomes).value_counts())
    if exclude:
        adata = adata[:, ~(chromosomes.isin(values=exclude))].copy()
    print(individual, "excluded chromosomes:", exclude, "/ remaining regions:", adata.n_vars)

    similarity_keys = [f"X_similarity_{method}_raw", "X_similarity", "X_shared_sites"]
    if clone == no_clone:
        print(individual, "no clone truth: similarity, correction and UPGMA tree only, without accuracy")
        if method == "correlation_fast":
            raw_similarity, shared_sites = correlation_fast(matrix=numpy.asarray(a=adata.X))
        else:
            raw_similarity, shared_sites = methyltree.similarity.compute_similarity_matrix(input_X_orig=numpy.asarray(a=adata.X), method=method)
        similarity = methyltree.similarity.correct_similarity_matrix(X_similarity_old=raw_similarity.copy(), fig_out=False, method="fast", epsilon=0.05)
        lineage_tree, order = upgma_tree(similarity=similarity)
        obsm_data = dict(zip(similarity_keys, [raw_similarity, similarity, shared_sites]))
    else:
        clone_counts = adata.obs[clone].astype(dtype=str).value_counts()
        print(clone_counts)
        print(individual, "clones with >= 2 cells:", (clone_counts.loc[~clone_counts.index.str.contains(pat="nan", regex=False)] >= 2).sum())

        with tempfile.TemporaryDirectory() as directory:
            adata, accuracy = methyltree.analysis.comprehensive_lineage_analysis(out_dir=directory, data_path=directory, save_data_des=individual, clone_key=clone, adata_orig=adata, compute_similarity=True, similarity_method=method, remove_celltype_signal=False, similarity_normalize=False, similarity_correction=True, perform_coarse_graining=False, heatmap_vmax_percentile=99.5, heatmap_vmin_percentile=40)

            accuracy_data = pandas.read_csv(filepath_or_buffer=f"{directory}/accuracy_{clone}_{individual}.csv")
            with open(file=f"{directory}/lineage_tree_{clone}_{individual}.txt", mode="r") as f:
                lineage_tree = f.read()

        print(accuracy_data)
        for key, value in accuracy.items():
            print(individual, key, value)
        order = numpy.asarray(a=adata.uns["order_x"], dtype=int)
        obsm_data = {key: numpy.asarray(a=adata.obsm[key], dtype=float) for key in similarity_keys}

    leaf_order = numpy.empty(shape=adata.n_obs, dtype=int)
    leaf_order[order] = numpy.arange(start=0, stop=adata.n_obs)
    adata.obs["MethylTree_order"] = leaf_order

    output_data = anndata.AnnData(obs=adata.obs.copy(), obsm=obsm_data)
    output_data.uns["lineage_tree"] = lineage_tree
    output_data.uns["parameters"] = {"Individual": individual, "clone": clone, "exclude": ",".join(exclude) if exclude else "none", "method": method, "seed": seed, "n_cells": adata.n_obs, "n_regions": adata.n_vars}
    if clone != no_clone:
        output_data.uns["accuracy"] = {key: float(value) for key, value in accuracy.items()}
        output_data.uns["accuracy_table"] = accuracy_data
        output_data.uns["ordered_clone_array"] = numpy.asarray(a=adata.uns["ordered_clone_array"], dtype=str)
    return output_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input H5AD file from Step 01", type=str)
    parser.add_argument("output", help="Output H5AD file", type=str)
    parser.add_argument("--individuals", help="Individuals to analyze (default: all in the input)", type=str, nargs="*", default=list())
    parser.add_argument("--clone", help=f"Clone column in obs (truth for accuracy), or '{no_clone}' for data without clone truth", type=str, default="large_clone_id")
    parser.add_argument("--exclude", help="Chromosomes to exclude", type=str, nargs="*", default=list())
    parser.add_argument("--method", help="Similarity method", choices=["correlation", "correlation_fast"], default="correlation_fast")
    parser.add_argument("--seed", help="Random seed (MethylTree random baseline)", type=int, default=42)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".h5ad"})
    step00.check_suffix(filename=args.output, suffixes={".h5ad"})

    notebook = notebook_pdf.Notebook(title="Run MethylTree", script=__file__, packages=("anndata", "biotite", "ete3", "methyltree", "numpy", "pandas", "scanpy", "scipy"))

    with notebook.cell(title="Read input"):
        input_data = anndata.read_h5ad(filename=args.input)
        print(input_data)
        assert (step00.sample_column in input_data.obs.columns), f"{step00.sample_column} is not in obs!!"
        assert (args.clone == no_clone) or (args.clone in input_data.obs.columns), f"{args.clone} is not in obs!!"

        available_individuals = sorted(set(input_data.obs[step00.sample_column].astype(dtype=str)))
        individual_list = args.individuals if args.individuals else available_individuals
        assert (set(individual_list) <= set(available_individuals)), f"Unknown individuals: {sorted(set(individual_list) - set(available_individuals))}!!"
        print("Individuals:", individual_list)
        print("Clone:", args.clone, "/ Excluded chromosomes:", args.exclude if args.exclude else "none", "/ Method:", args.method, "/ Seed:", args.seed)

    with notebook.cell(title="Run MethylTree per individual", note=f"Each individual is analyzed separately; trees are never merged across individuals. With --clone {no_clone}, MethylTree accuracy is not computed: the similarity (correlation_fast as matrix products), the MethylTree similarity correction and a UPGMA tree are built as in methyltree_core, without its clone check."):
        results = [run_individual(adata=input_data, individual=individual, clone=args.clone, exclude=args.exclude, method=args.method, seed=args.seed) for individual in tqdm.tqdm(iterable=individual_list, postfix=step00.main_file())]

        summary_data = pandas.DataFrame(data=[dict(result.uns["parameters"]) | (dict(result.uns["accuracy"]) if ("accuracy" in result.uns) else dict()) for result in results])
        print(summary_data)

    with notebook.cell(title="Merge individuals", note="Cell-by-cell matrices are block-diagonal: pairs across individuals are NaN."):
        obs_data = pandas.concat(objs=[result.obs for result in results])
        n_cells = len(obs_data)
        obsp_data: typing.Dict[str, numpy.ndarray] = dict()
        for key in results[0].obsm.keys():
            matrix = numpy.full(shape=(n_cells, n_cells), fill_value=numpy.nan)
            start = 0
            for result in results:
                end = start + result.n_obs
                matrix[start:end, start:end] = result.obsm[key]
                start = end
            obsp_data[key] = matrix

        output_data = anndata.AnnData(obs=obs_data, obsp=obsp_data)
        output_data.uns["MethylTree"] = {individual: dict(result.uns) for individual, result in zip(individual_list, results)}
        output_data.uns["parameters"] = {"individuals": individual_list, "clone": args.clone, "exclude": ",".join(args.exclude) if args.exclude else "none", "method": args.method, "seed": args.seed}
        print(output_data)

    with notebook.cell(title="Save"):
        output_data.write(filename=args.output, **step00.anndata_compressions)

    notebook.write_pdf(path=args.output)
