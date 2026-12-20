import argparse
import re

import anndata
import numpy
import pandas
import scipy.stats
import tqdm

import notebook_pdf
import step00


def region_chromosome(region: str) -> str:
    return re.split(pattern=r"[:_]", string=region, maxsplit=1)[0]


def within_statistics(matrix: numpy.ndarray, groups: numpy.ndarray, chunk: int) -> pandas.DataFrame:
    group_list = sorted(set(groups))
    n_regions = matrix.shape[1]
    observed = numpy.zeros(shape=(len(group_list), n_regions))
    sums = numpy.zeros(shape=(len(group_list), n_regions))
    squares = numpy.zeros(shape=(len(group_list), n_regions))

    for start in tqdm.tqdm(iterable=range(0, n_regions, chunk), postfix=step00.main_file()):
        block = numpy.asarray(a=matrix[:, start:start + chunk], dtype=numpy.float64)
        for index, group in enumerate(iterable=group_list):
            values = block[groups == group]
            mask = ~numpy.isnan(values)
            values = numpy.where(mask, values, 0.0)
            observed[index, start:start + chunk] = mask.sum(axis=0)
            sums[index, start:start + chunk] = values.sum(axis=0)
            squares[index, start:start + chunk] = (values * values).sum(axis=0)

    with numpy.errstate(divide="ignore", invalid="ignore"):
        group_means = sums / observed
        squared_deviations = numpy.clip(a=squares - sums * group_means, a_min=0.0, a_max=None)
    squared_deviations = numpy.where(observed > 0, squared_deviations, 0.0)
    degrees = numpy.clip(a=observed - 1, a_min=0, a_max=None).sum(axis=0)
    group_sizes = numpy.asarray(a=[(groups == group).sum() for group in group_list], dtype=numpy.float64)

    with numpy.errstate(divide="ignore", invalid="ignore"):
        within_variance = squared_deviations.sum(axis=0) / degrees
        pooled_mean = sums.sum(axis=0) / observed.sum(axis=0)
    return pandas.DataFrame(data={"within_variance": within_variance, "within_df": degrees, "pooled_mean": pooled_mean, "min_observed_cells": observed.min(axis=0), "min_observed_fraction": (observed / group_sizes[:, numpy.newaxis]).min(axis=0)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input H5AD file from Step 01", type=str)
    parser.add_argument("output", help="Output H5AD file with the selected regions only", type=str)
    parser.add_argument("--method", help="variance: top k by pooled within-individual variance; random: k regions drawn at random from the same eligible set", type=str, choices=["variance", "random"], default="variance")
    parser.add_argument("--k", help="Number of regions to keep", type=int, default=10000)
    parser.add_argument("--min-fraction", help="Eligible only if observed in at least this fraction of cells in every individual", type=float, default=0.1)
    parser.add_argument("--exclude", help="Chromosomes never selected", type=str, nargs="*", default=["chrX", "chrY", "chrM"])
    parser.add_argument("--seed", help="Random seed (method random)", type=int, default=42)
    parser.add_argument("--chunk", help="Regions per block when computing statistics", type=int, default=20000)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".h5ad"})
    step00.check_suffix(filename=args.output, suffixes={".h5ad"})
    assert (args.k > 0) and (0.0 <= args.min_fraction <= 1.0) and (args.chunk > 0), "Invalid --k, --min-fraction or --chunk!!"

    notebook = notebook_pdf.Notebook(title="Select regions", script=__file__, packages=("anndata", "numpy", "pandas", "scipy"))

    with notebook.cell(title="Read input"):
        input_data = anndata.read_h5ad(filename=args.input)
        print(input_data)
        assert (step00.sample_column in input_data.obs.columns), f"{step00.sample_column} is not in obs!!"
        groups = input_data.obs[step00.sample_column].astype(dtype=str).to_numpy()
        print(pandas.Series(data=groups).value_counts().sort_index())
        print("Method:", args.method, "/ k:", args.k, "/ Minimum fraction:", args.min_fraction, "/ Excluded chromosomes:", args.exclude if args.exclude else "none", "/ Seed:", args.seed)

    with notebook.cell(title="Region statistics", note=f"Per region and per {step00.sample_column}: observed cells (non-NaN), mean and sum of squared deviations from that individual's mean. within_variance pools them: sum of squared deviations over individuals / sum of (observed cells - 1). Differences between individual means do not enter it, so a region that only separates mice does not rank high. It uses X only: X holds no per-cell call counts, so sampling (binomial) noise of low-coverage entries is not removed."):
        region_data = within_statistics(matrix=input_data.X, groups=groups, chunk=args.chunk)
        region_data.index = input_data.var_names
        region_data["Chromosome"] = input_data.var_names.map(mapper=region_chromosome)
        print(region_data.describe().T)

    with notebook.cell(title="Eligible regions", note=f"Eligible: chromosome not in {args.exclude}, observed in at least {args.min_fraction} of the cells and in at least 2 cells in every individual. Both methods draw from this same set, so random k is the control for top k."):
        excluded = region_data["Chromosome"].isin(values=args.exclude)
        covered = (region_data["min_observed_fraction"] >= args.min_fraction) & (region_data["min_observed_cells"] >= 2)
        eligible = (~excluded) & covered & numpy.isfinite(region_data["within_variance"])
        print("Input regions:", len(region_data), "/ Excluded chromosomes:", int(excluded.sum()), "/ Below coverage:", int(((~excluded) & (~covered)).sum()), "/ Eligible:", int(eligible.sum()))
        assert (args.k <= eligible.sum()), f"--k {args.k} > {int(eligible.sum())} eligible regions!!"

        eligible_data = region_data.loc[eligible].copy()
        eligible_data["rank"] = eligible_data["within_variance"].rank(method="first", ascending=False).astype(dtype=int)
        print(eligible_data["within_variance"].describe(percentiles=[0.5, 0.9, 0.99]).to_dict())
        for column in ["min_observed_fraction", "pooled_mean"]:
            correlation = scipy.stats.spearmanr(a=eligible_data["within_variance"], b=eligible_data[column])
            print(f"Spearman rho, within_variance vs {column}: {correlation.statistic:.3f}")

    with notebook.cell(title="Select regions", note="variance keeps the k eligible regions with the largest within_variance (ties kept in input order). random keeps k eligible regions drawn without replacement. Selected regions keep their input order."):
        if args.method == "variance":
            selected = eligible_data.index[eligible_data["rank"] <= args.k]
        else:
            selected = pandas.Index(data=numpy.random.default_rng(seed=args.seed).choice(a=eligible_data.index.to_numpy(), size=args.k, replace=False))
        selected = input_data.var_names[input_data.var_names.isin(values=selected)]
        assert (len(selected) == args.k), "Selected region count differs from --k!!"

        print("Selected:", len(selected), "/ within_variance range:", float(eligible_data.loc[selected, "within_variance"].min()), "to", float(eligible_data.loc[selected, "within_variance"].max()))
        chromosome_counts = eligible_data.loc[selected, "Chromosome"].value_counts()
        print(chromosome_counts.reindex(index=sorted(chromosome_counts.index, key=lambda chromosome: step00.chromosome_order(chromosome=chromosome))).to_string())
        print(eligible_data.loc[selected].sort_values(by="rank").head(n=10))

    with notebook.cell(title="Save"):
        output_data = input_data[:, selected].copy()
        for column in ["within_variance", "within_df", "pooled_mean", "min_observed_fraction", "rank"]:
            output_data.var[f"selection_{column}"] = eligible_data.loc[selected, column].to_numpy()
        output_data.uns["region_selection"] = {"method": args.method, "k": args.k, "min_fraction": args.min_fraction, "exclude": ",".join(args.exclude) if args.exclude else "none", "seed": args.seed, "n_input": int(len(region_data)), "n_eligible": int(eligible.sum())}
        print(output_data)
        output_data.write_h5ad(filename=args.output, **step00.anndata_compressions)

    notebook.write_pdf(path=args.output)
