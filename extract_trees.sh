############################
########### GPST ###########
############################

## English
#python extract_constituency_trees.py --model models/en/gpst_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_trees/en_gpst_1.json
#python extract_constituency_trees.py --model models/en/gpst_2/step_262000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_trees/en_gpst_2.json
#python extract_constituency_trees.py --model models/en/gpst_3/step_262000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_trees/en_gpst_3.json
#
### German
#python extract_constituency_trees.py --model models/de/gpst_1/step_250000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/induced_trees/de_gpst_1.json
#python extract_constituency_trees.py --model models/de/gpst_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/induced_trees/de_gpst_2.json
#python extract_constituency_trees.py --model models/de/gpst_3/step_250000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/induced_trees/de_gpst_3.json
#
### Chinese
#python extract_constituency_trees.py --model models/zh/gpst_1/step_115000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_trees/zh_gpst_1.json
#python extract_constituency_trees.py --model models/zh/gpst_2/step_115000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_trees/zh_gpst_2.json
#python extract_constituency_trees.py --model models/zh/gpst_3/step_115000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_trees/zh_gpst_3.json

## Dyck-u
### val
python extract_constituency_trees.py --model models/dyckkm/gpst_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_gpst_1_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_gpst_2_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_gpst_3_val.json
### gen
python extract_constituency_trees.py --model models/dyckkm/gpst_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_gpst_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_gpst_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_gpst_3_gen.json

## Dyck-1
### val
python extract_constituency_trees.py --model models/dyckkm/gpst_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_gpst_1_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_gpst_2_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_gpst_3_val.json
### gen
python extract_constituency_trees.py --model models/dyckkm/gpst_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_gpst_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_gpst_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_gpst_3_gen.json

## Dyck-2
python extract_constituency_trees.py --model models/dyckkm/gpst_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_gpst_1_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_gpst_2_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_gpst_3_val.json
### gen
python extract_constituency_trees.py --model models/dyckkm/gpst_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_gpst_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_gpst_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_gpst_3_gen.json

## Dyck-64
python extract_constituency_trees.py --model models/dyckkm/gpst_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_gpst_1_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_gpst_2_val.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_gpst_3_val.json
### gen
python extract_constituency_trees.py --model models/dyckkm/gpst_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_gpst_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_gpst_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/gpst_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_gpst_3_gen.json

############################
############ SF ############
############################

## English
python extract_constituency_trees.py --model models/en/sf_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_trees/en_sf_1.json
python extract_constituency_trees.py --model models/en/sf_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_trees/en_sf_2.json
python extract_constituency_trees.py --model models/en/sf_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/induced_trees/en_sf_3.json

## German
python extract_constituency_trees.py --model models/de/sf_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_trees/de_sf_1.json
python extract_constituency_trees.py --model models/de/sf_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_trees/de_sf_2.json
python extract_constituency_trees.py --model models/de/sf_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/induced_trees/de_sf_3.json

## Chinese
python extract_constituency_trees.py --model models/zh/sf_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_trees/zh_sf_1.json
python extract_constituency_trees.py --model models/zh/sf_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_trees/zh_sf_2.json
python extract_constituency_trees.py --model models/zh/sf_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/induced_trees/zh_sf_3.json

## Dyck-u
### val
python extract_constituency_trees.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_sf_1_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_sf_2_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_sf_3_val.json
### gen
python extract_constituency_trees.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_sf_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_sf_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/induced_trees/dyck-u_sf_3_gen.json

## Dyck-1
### val
python extract_constituency_trees.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_sf_1_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_sf_2_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_sf_3_val.json

### gen
python extract_constituency_trees.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_sf_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_sf_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/induced_trees/dyck-k1_sf_3_gen.json


## Dyck-2
### val
python extract_constituency_trees.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_sf_1_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_sf_2_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_sf_3_val.json

### gen
python extract_constituency_trees.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_sf_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_sf_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/induced_trees/dyck-k2_sf_3_gen.json


## Dyck-64
### val
python extract_constituency_trees.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_sf_1_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_sf_2_val.json
python extract_constituency_trees.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_sf_3_val.json

### gen
python extract_constituency_trees.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_sf_1_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_sf_2_gen.json
python extract_constituency_trees.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/induced_trees/dyck-k64_sf_3_gen.json


