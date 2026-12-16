import argparse
import os
import shutil
import typing

import numpy
import pandas
import pyarrow
import pyarrow.parquet
import tqdm

import notebook_pdf
import step00

writer_options = {"compression": "zstd", "use_dictionary": ["Sample", "Chromosome", "Beta"], "column_encoding": {"Start": "DELTA_BINARY_PACKED", "End": "DELTA_BINARY_PACKED", "Depth": "DELTA_BINARY_PACKED"}, "write_statistics": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input Parquet file from Step 05", type=str)
    parser.add_argument("output", help="Output Parquet file", type=str)
    parser.add_argument("--fraction", help="Fraction of rows kept in each cell", type=float, default=0.001)
    parser.add_argument("--seed", help="Random seed", type=int, default=42)

    args = parser.parse_args()

    step00.check_suffix(filename=args.input, suffixes={".parquet"})
    step00.check_suffix(filename=args.output, suffixes={".parquet"})
    assert (0.0 < args.fraction <= 1.0), "Fraction must be in (0, 1]!!"
    assert os.path.isfile(path=args.input), f"{args.input} is not a file!!"
    assert (os.path.abspath(path=args.input) != os.path.abspath(path=args.output)), "Input and output are the same!!"

    notebook = notebook_pdf.Notebook(title="Subsample Parquet file", script=__file__, packages=("numpy", "pandas", "pyarrow"))

    with notebook.cell(title="Read Parquet metadata"):
        source = pyarrow.parquet.ParquetFile(source=args.input)
        print("Rows:", source.metadata.num_rows, "/ Row groups (cells):", source.metadata.num_row_groups)
        print(source.schema_arrow)
        print("Fraction:", args.fraction, "/ Seed:", args.seed)

    with notebook.cell(title="Subsample rows per cell", note=f"Each row group holds one cell. In each row group, round({args.fraction} x rows) rows (at least one) are drawn without replacement with numpy.random.default_rng(seed={args.seed}), and the drawn rows keep their input order. Row groups are visited in file order, so the same input, fraction and seed give the same output. Schema, encodings and cell order follow the input."):
        generator = numpy.random.default_rng(seed=args.seed)
        partial = f"{args.output}.partial"
        if os.path.isdir(s=partial):
            shutil.rmtree(path=partial)

        summary_rows: typing.List[typing.Dict[str, typing.Any]] = list()
        with pyarrow.parquet.ParquetWriter(where=partial, schema=source.schema_arrow, **writer_options) as writer:
            for index in tqdm.tqdm(iterable=range(source.metadata.num_row_groups), postfix=step00.main_file()):
                table = source.read_row_group(i=index)
                samples = table["Sample"].unique().to_pylist()
                assert (len(samples) == 1), f"Row group {index}: {len(samples)} cells!!"
                n_keep = max(1, int(table.num_rows * args.fraction + 0.5))
                keep = numpy.sort(a=generator.choice(a=table.num_rows, size=n_keep, replace=False))
                writer.write_table(table=table.take(indices=keep), row_group_size=n_keep)
                summary_rows.append({"Sample": samples[0], "input_rows": table.num_rows, "output_rows": n_keep})

        if os.path.isdir(s=args.output):
            shutil.rmtree(path=args.output)
        os.replace(src=partial, dst=args.output)

        summary_data = pandas.DataFrame(data=summary_rows)
        print("Cells:", len(summary_data), "/ Input rows:", int(summary_data["input_rows"].sum()), "/ Output rows:", int(summary_data["output_rows"].sum()), "/ Realized fraction:", float(summary_data["output_rows"].sum() / summary_data["input_rows"].sum()))
        print("Output size (GiB):", round(number=os.path.getsize(filename=args.output) / 1024 ** 3, ndigits=4))

    with notebook.cell(title="Check Parquet file"):
        metadata = pyarrow.parquet.ParquetFile(source=args.output).metadata
        assert (metadata.num_rows == summary_data["output_rows"].sum()), "Row count differs!!"
        assert (metadata.num_row_groups == len(summary_data)), "Row group count differs!!"
        for index, sample in enumerate(iterable=summary_data["Sample"]):
            statistics = metadata.row_group(i=index).column(i=0).statistics
            assert (statistics.min == sample) and (statistics.max == sample), f"Row group {index} is not {sample}!!"
        print("Rows:", metadata.num_rows, "/ Row groups (cells):", metadata.num_row_groups)
        print(summary_data[["input_rows", "output_rows"]].describe().T)

    with notebook.cell(title="Read back with pandas"):
        print(pandas.read_parquet(path=args.output, filters=[("Sample", "==", summary_data["Sample"].iloc[0])]).head(n=10))

    notebook.write_pdf(path=args.output)
