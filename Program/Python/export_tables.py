import argparse
import gzip
import os
import shutil
import tempfile
import typing
import zipfile

import anndata
import pandas
import tqdm

import notebook_pdf
import step00

excel_max_rows = 1048576 - 1
excel_max_columns = 16384


def table_name(filename: str) -> str:
    name = os.path.basename(p=filename)
    for suffix in [".tsv.gz", ".tsv", ".h5ad"]:
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]
    raise ValueError(f"{filename} has an unsupported suffix!!")


def read_tsv(filename: str) -> pandas.DataFrame:
    data = pandas.read_csv(filepath_or_buffer=filename, sep="\t", float_precision="round_trip", low_memory=False)
    data.columns = [("" if column.startswith("Unnamed: ") else column) for column in data.columns]
    return data


def read_methyltree(filename: str) -> typing.Dict[str, pandas.DataFrame]:
    input_data = anndata.read_h5ad(filename=filename)
    assert ("MethylTree" in input_data.uns), f"{filename} is not an output of run_methyltree.py!!"

    clone_tables: typing.List[pandas.DataFrame] = list()
    for adata in step00.split_methyltree(adata=input_data):
        if "accuracy_table" not in adata.uns:
            continue
        clone_data = adata.uns["accuracy_table"].copy()
        assert (step00.sample_column not in clone_data.columns) and ("exclude" not in clone_data.columns), f"{filename}: accuracy_table already has {step00.sample_column} or exclude!!"
        clone_data.insert(loc=0, column="exclude", value=adata.uns["parameters"]["exclude"])
        clone_data.insert(loc=0, column=step00.sample_column, value=adata.uns["parameters"]["Individual"])
        clone_tables.append(clone_data)

    name = table_name(filename=filename)
    tables = {f"{name}.clones": pandas.concat(objs=clone_tables, ignore_index=True)} if clone_tables else dict()
    return tables | {f"{name}.cells": input_data.obs.rename_axis(index="Cell").reset_index()}


def copy_tsv(source: str, destination: str) -> None:
    if source.lower().endswith(".gz"):
        reader = gzip.open(filename=source, mode="rb")
    else:
        reader = open(file=source, mode="rb")
    with reader, open(file=destination, mode="wb") as writer:
        shutil.copyfileobj(fsrc=reader, fdst=writer)


def write_xlsx(data: pandas.DataFrame, filename: str) -> int:
    assert (data.shape[1] <= excel_max_columns), f"{filename}: {data.shape[1]} columns exceed the Excel limit ({excel_max_columns})!!"
    starts = list(range(0, max(len(data), 1), excel_max_rows))
    with pandas.ExcelWriter(path=filename, engine="openpyxl") as writer:
        for index, start in enumerate(iterable=starts):
            sheet_name = "Table" if (len(starts) == 1) else f"Table_{index + 1}"
            data.iloc[start:start + excel_max_rows].to_excel(excel_writer=writer, sheet_name=sheet_name, index=False, freeze_panes=(1, 0))
    return len(starts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Input TSV(.gz) files, or H5AD files from run_methyltree.py", type=str, nargs="+")
    parser.add_argument("output", help="Output ZIP file", type=str)

    args = parser.parse_args()

    step00.check_suffixes(filenames=args.input, suffixes={".tsv", ".tsv.gz", ".h5ad"})
    step00.check_suffix(filename=args.output, suffixes={".zip"})

    notebook = notebook_pdf.Notebook(title="Export tables", script=__file__, packages=("anndata", "openpyxl", "pandas"))

    with notebook.cell(title="Read tables", note="A TSV input becomes one table. An H5AD input from run_methyltree.py becomes per-clone accuracy (.clones) and per-cell obs (.cells); without clone truth (clone 'none'), only .cells is written."):
        tables: typing.Dict[str, pandas.DataFrame] = dict()
        sources: typing.Dict[str, str] = dict()

        for file in tqdm.tqdm(iterable=args.input, postfix=step00.main_file()):
            if file.lower().endswith(".h5ad"):
                new_tables = read_methyltree(filename=file)
            else:
                name = table_name(filename=file)
                new_tables = {name: read_tsv(filename=file)}
                sources[name] = file

            duplicated = sorted(set(new_tables) & set(tables))
            assert (not duplicated), f"Duplicated table names: {duplicated}!!"
            tables.update(new_tables)

        for name, data in tables.items():
            print(name, data.shape)

    with tempfile.TemporaryDirectory() as directory:
        table_list: typing.List[str] = list()

        with notebook.cell(title="Write TSV and XLSX", note=f"A TSV input is copied byte for byte (decompressed). In XLSX, missing values are empty cells, and a table longer than {excel_max_rows} rows is split into sheets Table_1, Table_2, and so on."):
            for name, data in tqdm.tqdm(iterable=tables.items(), postfix=step00.main_file()):
                tsv_file = f"{directory}/{name}.tsv"
                if name in sources:
                    copy_tsv(source=sources[name], destination=tsv_file)
                else:
                    data.to_csv(path_or_buf=tsv_file, sep="\t", index=False)

                xlsx_file = f"{directory}/{name}.xlsx"
                sheets = write_xlsx(data=data, filename=xlsx_file)
                print(name, "rows:", len(data), "/ columns:", data.shape[1], "/ sheets:", sheets)
                table_list.extend([tsv_file, xlsx_file])

        with notebook.cell(title="Save"):
            with zipfile.ZipFile(file=args.output, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zip_file:
                for table in tqdm.tqdm(iterable=table_list, postfix=step00.main_file()):
                    zip_file.write(filename=table, arcname=os.path.basename(p=table))

        notebook.write_pdf(path=args.output)
