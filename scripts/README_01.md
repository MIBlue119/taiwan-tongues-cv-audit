# 01_metadata_transcript_check.py

Compares the metadata and transcripts of the Hugging Face dataset
`adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-zhtw` (TT) with Mozilla Common Voice (CV):
TT TSVs vs TT WebDataset JSON, TT zh-TW clips vs CV 25.0 zh-TW TSVs, TT zh-CN clips vs
two partial CV zh-CN mirrors, a filename-independent sentence-pool test, and a
client_id (speaker) comparison. The method is described in the script docstring.

## Requirements

Python 3.11, pandas, pyarrow, and OpenCC (`opencc` or `pip install opencc-python-reimplemented`).
No GPU. No audio is decoded. A full run takes about 30 s and uses about 0.6 GB RAM.

## Inputs (relative to the repo root)

| arg | default | content |
|---|---|---|
| `--tt` | `data/tt` | `train.tsv`, `test.tsv`, `train/*.tar`, `test/*.tar` |
| `--cv-zhtw` | `data/cv25_zhtw/source` | CV 25.0 zh-TW `validated/other/invalidated/train/dev/test.tsv`, `validated_sentences.tsv`, `clip_durations.tsv` |
| `--cv-zhcn-keeve` | `data/cv21_zhcn_keeve101` | `data/*.parquet` (CV 21.0 zh-CN official splits) |
| `--cv-zhcn-masuidrive` | `data/cv17_zhcn_masuidrive` | `*.parquet` (CV 17.0 zh-CN speaker subset) |
| `--download-log` | `data/download_zhcn.log` | optional; only used to report whether the zh-CN downloads finished |
| `--out` | `results/01_metadata` | output directory |
| `--skip-zhcn` | off | skip the zh-CN parquet sources |

If a zh-CN source directory is missing or a parquet file can't be read, the script
keeps going and records the missing source and its coverage in the report.

## Run

```bash
python scripts/01_metadata_transcript_check.py --tt data/tt --cv-zhtw data/cv25_zhtw/source \
  --cv-zhcn-keeve data/cv21_zhcn_keeve101 --cv-zhcn-masuidrive data/cv17_zhcn_masuidrive \
  --out results/01_metadata
```

## Outputs (`results/01_metadata/`)

- `summary.json`: every number, machine-readable
- `report.md`: tables, in English
- `zhtw_field_mismatches.csv`: every TT zh-TW row that differs from CV 25.0 in any of client_id, sentence_id, sentence, age or gender, with a sentence-difference class
- `tt_train_in_cv_test.csv`: TT train clips that are in the CV 25.0 official `test.tsv` or `dev.tsv` (see the `cv_split` column)
- `zhcn_sentence_examples.csv`: 20 evenly spaced TT/CV/OpenCC (`s2twp`, `s2t`) triples
- `zhcn_sentence_mismatches.csv`: zh-CN rows that still differ after `s2twp` or `s2t` conversion and normalization
- `unmatched.csv`: TT rows not found in any available CV source

The output is deterministic: two runs on the same inputs give byte-identical files.
