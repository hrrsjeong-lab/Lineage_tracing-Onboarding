# Variables
SHELL = /bin/bash -O globstar
.SHELLFLAGS = -o pipefail -c
CPUS = 10
MEMS = 100
MEM_PER_CPU = $(shell echo '$(MEMS)/$(CPUS)' | bc)

# Programs
SLURM = srun --chdir=$(abspath .) --cpus-per-task=$(CPUS) --export=ALL --job-name="$(PROJECT): $(@F)" --mem=$(MEMS)G --mail-user="$(MAIL)" --mail-type=FAIL
PYTHON = /home/Live/jaewoong/Lineage_tracing-Onboarding/.venv/bin/python3 -B -u -X faulthandler
R = /usr/bin/env RENV_CONFIG_SYNCHRONIZED_CHECK=FALSE /usr/bin/Rscript
rwildcard = $(foreach d,$(wildcard $(1:=/*)),$(call rwildcard,$d,$2) $(filter $(subst *,%,$2),$d))
product = $(foreach x,$1,$(addprefix $x.,$2))

# References
DARLIN_DIR = /home/Store/MethylTree/metadata/DARLIN_HSC/downstream_R
DARLIN_SAMPLE = $(DARLIN_DIR)/df_sample/sample_sheet.tsv.gz
DARLIN_H5AD = $(addprefix $(DARLIN_DIR)/out_dir/mouse_,$(addsuffix _neutral_thresh_DARLIN_HSC_BM_0.66_0.92_readcutoff3_minCov0.1_met_ExcludeSex0.h5ad,$(MICE)))
KIDNEY_DIR = /home/Store/S-BSST2647/Files/sciMET_mKidney_processed_Ultima
KIDNEY_MICE = SDKZ0004Y1 SDKZ0005Y2 SDKZ0006Y3 SDKZ0011O1 SDKZ0012O2 SDKZ0013O3

# Constants
MAIL = jaewoong@localhost
PROJECT = Lineage
MICE = LL731 LL901 LL653E1 LL653E6
OPTIMAL = Darlin
CLONE_DATASETS = Test Darlin
DATASETS = Test Darlin Mice
SEX_MODES = IncludeSex ExcludeSex

# Options
CLONE_Test = large_clone_id
CLONE_Darlin = large_clone_id
CLONE_Mice = none
EXCLUDE_IncludeSex =
EXCLUDE_ExcludeSex = chrX chrY chrM
MAIL_ATTACH = --content-type=text/plain -A
MAIL_LINES = 10
notify_fail = || { status=$$?; tail -n $(MAIL_LINES) $(1) | mail -s "[$(PROJECT)] $(@F) failed on $$(hostname)" $(MAIL_ATTACH) $(1) "$(MAIL)"; exit $$status; }
LOGGING = 1>$(abspath $@).log 2>&1 $(call notify_fail,$(abspath $@).log)
LOGGING_DIR = 1>$(abspath $(@D)).log 2>&1 $(call notify_fail,$(abspath $(@D)).log)
LOGGING_TEE = 2>&1 | tee $(abspath $@).log

all: test optimal step01 step02 step03 step04 step05 step06
	@date | mail -s "[$(PROJECT)] Making $@ has been finished on $(shell hostname)" "$(MAIL)"
.PHONY: all

clean:
.PHONY: clean

test: step01-test step02-test step03-test step04-test
	@date | mail -s "[$(PROJECT)] Making $@ has been finished on $(shell hostname)" "$(MAIL)"
.PHONY: test

optimal: step01-optimal step02-optimal step03-optimal step04-optimal
	@date | mail -s "[$(PROJECT)] Making $@ has been finished on $(shell hostname)" "$(MAIL)"
.PHONY: optimal

# Step 01 (Scanpy import)
Output/01_Scanpy_import:
	mkdir -p $@

Output/01_Scanpy_import/Test.h5ad: Python/import_h5ad.py /home/Store/MethylTree/metadata/DARLIN_HSC/downstream_R/out_dir/mouse_LL653E1_neutral_thresh_DARLIN_HSC_BM_0.66_0.92_readcutoff3_minCov0.1_met_ExcludeSex0.h5ad $(DARLIN_SAMPLE) | Output/01_Scanpy_import
	$(SLURM) $(PYTHON) $(abspath $^ $@) --names LL653E1 --clone "large_clone_id" --join "outer" $(LOGGING)

Output/01_Scanpy_import/Darlin.h5ad: Python/import_h5ad.py $(DARLIN_H5AD) $(DARLIN_SAMPLE) | Output/01_Scanpy_import
	$(SLURM) $(PYTHON) $(abspath $^ $@) --names $(MICE) --clone "large_clone_id" --join "outer" $(LOGGING)

Output/01_Scanpy_import/Mice.h5ad: Python/import_allc.py $(addprefix $(KIDNEY_DIR)/,$(KIDNEY_MICE)) | Output/01_Scanpy_import
	$(SLURM) $(PYTHON) $(abspath $^ $@) --names $(KIDNEY_MICE) --window 500 --min-calls 1 --min-fraction 0.1 --join inner --cpus $(CPUS) $(LOGGING)

step01-test: Output/01_Scanpy_import/Test.h5ad
step01-optimal: Output/01_Scanpy_import/$(OPTIMAL).h5ad
step01: $(addprefix Output/01_Scanpy_import/,$(addsuffix .h5ad,$(DATASETS)))
.PHONY: step01-test step01-optimal step01

# Step 02 (QC covered regions)
Output/02_QC_covered_regions:
	mkdir -p $@

Output/02_QC_covered_regions/Figures:
	mkdir -p $@

Output/02_QC_covered_regions/Tables:
	mkdir -p $@

Output/02_QC_covered_regions/%.cell.tsv.gz: Python/qc_covered_regions.py Output/01_Scanpy_import/%.h5ad | Output/02_QC_covered_regions
	$(SLURM) $(PYTHON) $(abspath $^ $@) --target "cell" $(LOGGING)

Output/02_QC_covered_regions/%.region.tsv.gz: Python/qc_covered_regions.py Output/01_Scanpy_import/%.h5ad | Output/02_QC_covered_regions
	$(SLURM) $(PYTHON) $(abspath $^ $@) --target "region" $(LOGGING)

Output/02_QC_covered_regions/Figures/%.zip: Python/draw_covered_regions.py Output/02_QC_covered_regions/%.cell.tsv.gz Output/02_QC_covered_regions/%.region.tsv.gz | Output/02_QC_covered_regions/Figures
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

Output/02_QC_covered_regions/Tables/%.zip: Python/export_tables.py Output/02_QC_covered_regions/%.cell.tsv.gz Output/02_QC_covered_regions/%.region.tsv.gz | Output/02_QC_covered_regions/Tables
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

step02-test: Output/02_QC_covered_regions/Test.cell.tsv.gz Output/02_QC_covered_regions/Test.region.tsv.gz Output/02_QC_covered_regions/Figures/Test.zip Output/02_QC_covered_regions/Tables/Test.zip
step02-optimal: Output/02_QC_covered_regions/$(OPTIMAL).cell.tsv.gz Output/02_QC_covered_regions/$(OPTIMAL).region.tsv.gz Output/02_QC_covered_regions/Figures/$(OPTIMAL).zip Output/02_QC_covered_regions/Tables/$(OPTIMAL).zip
step02: $(addprefix Output/02_QC_covered_regions/,$(addsuffix .cell.tsv.gz,$(DATASETS))) $(addprefix Output/02_QC_covered_regions/,$(addsuffix .region.tsv.gz,$(DATASETS))) $(addprefix Output/02_QC_covered_regions/Figures/,$(addsuffix .zip,$(DATASETS))) $(addprefix Output/02_QC_covered_regions/Tables/,$(addsuffix .zip,$(DATASETS)))
.PHONY: step02-test step02-optimal step02

# Step 03 (MethylTree per individual)
Output/03_MethylTree:
	mkdir -p $@

Output/03_MethylTree/Figures:
	mkdir -p $@

Output/03_MethylTree/Tables:
	mkdir -p $@

Output/03_MethylTree/%.IncludeSex.h5ad: Python/run_methyltree.py Output/01_Scanpy_import/%.h5ad | Output/03_MethylTree
	$(SLURM) $(PYTHON) $(abspath $^ $@) --clone "$(CLONE_$*)" --exclude $(EXCLUDE_IncludeSex) $(LOGGING)

Output/03_MethylTree/%.ExcludeSex.h5ad: Python/run_methyltree.py Output/01_Scanpy_import/%.h5ad | Output/03_MethylTree
	$(SLURM) $(PYTHON) $(abspath $^ $@) --clone "$(CLONE_$*)" --exclude $(EXCLUDE_ExcludeSex) $(LOGGING)

Output/03_MethylTree/%.tsv.gz: Python/summarize_methyltree.py $(addprefix Output/03_MethylTree/%.,$(addsuffix .h5ad,$(SEX_MODES))) | Output/03_MethylTree
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

Output/03_MethylTree/Figures/%.zip: Python/draw_methyltree.py $(addprefix Output/03_MethylTree/%.,$(addsuffix .h5ad,$(SEX_MODES))) | Output/03_MethylTree/Figures
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

Output/03_MethylTree/Tables/%.zip: Python/export_tables.py Output/03_MethylTree/%.tsv.gz $(addprefix Output/03_MethylTree/%.,$(addsuffix .h5ad,$(SEX_MODES))) | Output/03_MethylTree/Tables
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

step03-test: $(addprefix Output/03_MethylTree/Test.,$(addsuffix .h5ad,$(SEX_MODES))) Output/03_MethylTree/Test.tsv.gz Output/03_MethylTree/Figures/Test.zip Output/03_MethylTree/Tables/Test.zip
step03-optimal: $(addprefix Output/03_MethylTree/$(OPTIMAL).,$(addsuffix .h5ad,$(SEX_MODES))) Output/03_MethylTree/$(OPTIMAL).tsv.gz Output/03_MethylTree/Figures/$(OPTIMAL).zip Output/03_MethylTree/Tables/$(OPTIMAL).zip
step03: $(call product,$(addprefix Output/03_MethylTree/,$(DATASETS)),$(addsuffix .h5ad,$(SEX_MODES))) $(addprefix Output/03_MethylTree/,$(addsuffix .tsv.gz,$(DATASETS))) $(addprefix Output/03_MethylTree/Figures/,$(addsuffix .zip,$(DATASETS))) $(addprefix Output/03_MethylTree/Tables/,$(addsuffix .zip,$(DATASETS)))
.PHONY: step03-test step03-optimal step03

# Step 04 (Coverage down-sampling)
Output/04_Downsampling:
	mkdir -p $@

Output/04_Downsampling/Figures:
	mkdir -p $@

Output/04_Downsampling/Tables:
	mkdir -p $@

Output/04_Downsampling/%.tsv.gz: Python/downsample_methyltree.py Output/01_Scanpy_import/%.h5ad | Output/04_Downsampling
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

Output/04_Downsampling/Figures/%.zip: Python/draw_downsampling.py Output/04_Downsampling/%.tsv.gz | Output/04_Downsampling/Figures
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

Output/04_Downsampling/Tables/%.zip: Python/export_tables.py Output/04_Downsampling/%.tsv.gz | Output/04_Downsampling/Tables
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

step04-test: Output/04_Downsampling/Test.tsv.gz Output/04_Downsampling/Figures/Test.zip Output/04_Downsampling/Tables/Test.zip
step04-optimal: Output/04_Downsampling/$(OPTIMAL).tsv.gz Output/04_Downsampling/Figures/$(OPTIMAL).zip Output/04_Downsampling/Tables/$(OPTIMAL).zip
step04: $(addprefix Output/04_Downsampling/,$(addsuffix .tsv.gz,$(CLONE_DATASETS))) $(addprefix Output/04_Downsampling/Figures/,$(addsuffix .zip,$(CLONE_DATASETS))) $(addprefix Output/04_Downsampling/Tables/,$(addsuffix .zip,$(CLONE_DATASETS)))
.PHONY: step04-test step04-optimal step04

# Step 05 (Global methylation per cell)
Output/05_Global_methylation:
	mkdir -p $@

Output/05_Global_methylation/Figures:
	mkdir -p $@

Output/05_Global_methylation/Darlin.parquet: Python/region_methylation.py Output/01_Scanpy_import/Darlin.h5ad | Output/05_Global_methylation
	$(SLURM) $(PYTHON) $(abspath $^ $@) $(LOGGING)

Output/05_Global_methylation/Mice.parquet: Python/global_methylation.py $(addprefix $(KIDNEY_DIR)/,$(KIDNEY_MICE)) | Output/05_Global_methylation
	$(SLURM) $(PYTHON) $(abspath $^ $@) --names $(KIDNEY_MICE) --cpus $(CPUS) $(LOGGING)

Output/05_Global_methylation/Test.parquet: Python/subsample_parquet.py Output/05_Global_methylation/Mice.parquet | Output/05_Global_methylation
	$(SLURM) $(PYTHON) $(abspath $^ $@) --fraction 0.001 --seed 42 $(LOGGING)

Output/05_Global_methylation/Figures/Test.zip: Python/draw_methylation.py Output/05_Global_methylation/Test.parquet Output/01_Scanpy_import/Mice.h5ad | Output/05_Global_methylation/Figures
	$(SLURM) $(PYTHON) $(abspath $^ $@) --cpus $(CPUS) $(LOGGING)

Output/05_Global_methylation/Figures/%.zip: Python/draw_methylation.py Output/05_Global_methylation/%.parquet Output/01_Scanpy_import/%.h5ad | Output/05_Global_methylation/Figures
	$(SLURM) $(PYTHON) $(abspath $^ $@) --window 100000 --cpus $(CPUS) $(LOGGING)

step05: $(addprefix Output/05_Global_methylation/,$(addsuffix .parquet,$(DATASETS))) $(addprefix Output/05_Global_methylation/Figures/,$(addsuffix .zip,$(DATASETS)))
.PHONY: step05


# Step 06 (Region selection)
Output/06_Region_selection:
	mkdir -p $@

Output/06_Region_selection/MethylTree:
	mkdir -p $@

Output/06_Region_selection/Test.%.h5ad: Python/select_regions.py Output/01_Scanpy_import/Test.h5ad | Output/06_Region_selection
	$(SLURM) $(PYTHON) $(abspath $^ $@) --method $(word 1,$(subst ., ,$*)) --k $(word 2,$(subst ., ,$*)) $(LOGGING)

Output/06_Region_selection/Darlin.%.h5ad: Python/select_regions.py Output/01_Scanpy_import/Darlin.h5ad | Output/06_Region_selection
	$(SLURM) $(PYTHON) $(abspath $^ $@) --method $(word 1,$(subst ., ,$*)) --k $(word 2,$(subst ., ,$*)) $(LOGGING)

Output/06_Region_selection/Mice.%.h5ad: Python/select_regions.py Output/01_Scanpy_import/Mice.h5ad | Output/06_Region_selection
	$(SLURM) $(PYTHON) $(abspath $^ $@) --method $(word 1,$(subst ., ,$*)) --k $(word 2,$(subst ., ,$*)) $(LOGGING)

Output/06_Region_selection/MethylTree/%.h5ad: Python/run_methyltree.py Output/06_Region_selection/%.h5ad | Output/06_Region_selection/MethylTree
	$(SLURM) $(PYTHON) $(abspath $^ $@) --clone "$(CLONE_$(firstword $(subst ., ,$*)))" --exclude $(EXCLUDE_ExcludeSex) $(LOGGING)

step06-test: $(call product,Output/06_Region_selection/Test Output/06_Region_selection/MethylTree/Test,$(addsuffix .h5ad,variance.1000 random.1000))
step06-optimal: $(call product,Output/06_Region_selection/$(OPTIMAL) Output/06_Region_selection/MethylTree/$(OPTIMAL),$(addsuffix .h5ad,$(call product,variance random,5000 10000 20000 50000)))
step06: $(call product,$(addprefix Output/06_Region_selection/,$(CLONE_DATASETS)) $(addprefix Output/06_Region_selection/MethylTree/,$(CLONE_DATASETS)),$(addsuffix .h5ad,$(call product,variance random,5000 10000 20000 50000)))
.PHONY: step06-test step06-optimal step06
