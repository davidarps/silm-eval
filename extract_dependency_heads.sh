
############################
############ SF ############
############################

## English
python extract_dependency_heads.py --model models/en/sf_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_heads/en_sf_1.csv
python extract_dependency_heads.py --model models/en/sf_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_heads/en_sf_2.csv
python extract_dependency_heads.py --model models/en/sf_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_heads/en_sf_3.csv

## German
python extract_dependency_heads.py --model models/de/sf_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_heads/de_sf_1.csv
python extract_dependency_heads.py --model models/de/sf_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_heads/de_sf_2.csv
python extract_dependency_heads.py --model models/de/sf_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_heads/de_sf_3.csv

## Chinese
python extract_dependency_heads.py --model models/zh/sf_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_heads/zh_sf_1.csv
python extract_dependency_heads.py --model models/zh/sf_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_heads/zh_sf_2.csv
python extract_dependency_heads.py --model models/zh/sf_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_heads/zh_sf_3.csv

## Dyck-u
### val
python extract_dependency_heads.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_sf_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_sf_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_sf_3_val.csv
### gen
python extract_dependency_heads.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_sf_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_sf_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_sf_3_gen.csv

## Dyck-1
### val
python extract_dependency_heads.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_sf_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_sf_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_sf_3_val.csv

### gen
python extract_dependency_heads.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_sf_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_sf_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_sf_3_gen.csv


## Dyck-2
### val
python extract_dependency_heads.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_sf_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_sf_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_sf_3_val.csv

### gen
python extract_dependency_heads.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_sf_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_sf_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_sf_3_gen.csv


## Dyck-64
### val
python extract_dependency_heads.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_sf_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_sf_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_sf_3_val.csv

### gen
python extract_dependency_heads.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_sf_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_sf_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_sf_3_gen.csv


############################
########### UDGN ###########
############################

## English
python extract_dependency_heads.py --model models/en/udgn_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_heads/en_udgn_1.csv
python extract_dependency_heads.py --model models/en/udgn_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_heads/en_udgn_2.csv
python extract_dependency_heads.py --model models/en/udgn_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_heads/en_udgn_3.csv

## German
python extract_dependency_heads.py --model models/de/udgn_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_heads/de_udgn_1.csv
python extract_dependency_heads.py --model models/de/udgn_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_heads/de_udgn_2.csv
python extract_dependency_heads.py --model models/de/udgn_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_heads/de_udgn_3.csv

## Chinese
python extract_dependency_heads.py --model models/zh/udgn_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_heads/zh_udgn_1.csv
python extract_dependency_heads.py --model models/zh/udgn_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_heads/zh_udgn_2.csv
python extract_dependency_heads.py --model models/zh/udgn_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_heads/zh_udgn_3.csv

## Dyck-u
### val
python extract_dependency_heads.py --model models/dyckkm/udgn_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_udgn_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_udgn_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_udgn_3_val.csv
### gen
python extract_dependency_heads.py --model models/dyckkm/udgn_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_udgn_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_udgn_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_heads/dyck-u_udgn_3_gen.csv

## Dyck-1
### val
python extract_dependency_heads.py --model models/dyckkm/udgn_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_udgn_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_udgn_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_udgn_3_val.csv

### gen
python extract_dependency_heads.py --model models/dyckkm/udgn_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_udgn_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_udgn_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_heads/dyck-k1_udgn_3_gen.csv


## Dyck-2
### val
python extract_dependency_heads.py --model models/dyckkm/udgn_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_udgn_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_udgn_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_udgn_3_val.csv

### gen
python extract_dependency_heads.py --model models/dyckkm/udgn_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_udgn_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_udgn_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_heads/dyck-k2_udgn_3_gen.csv


## Dyck-64
### val
python extract_dependency_heads.py --model models/dyckkm/udgn_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_udgn_1_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_udgn_2_val.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_udgn_3_val.csv

### gen
python extract_dependency_heads.py --model models/dyckkm/udgn_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_udgn_1_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_udgn_2_gen.csv
python extract_dependency_heads.py --model models/dyckkm/udgn_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_heads/dyck-k64_udgn_3_gen.csv
