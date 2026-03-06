############################
########### GPST ###########
############################

## English
python tree_triviality_gpst.py --model models/en/gpst_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_gpst_triviality.json
python tree_triviality_gpst.py --model models/en/gpst_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_gpst_triviality.json
python tree_triviality_gpst.py --model models/en/gpst_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_gpst_triviality.json
#
#
### German
python tree_triviality_gpst.py --model models/de/gpst_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/de_gpst_triviality.json
python tree_triviality_gpst.py --model models/de/gpst_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/de_gpst_triviality.json
python tree_triviality_gpst.py --model models/de/gpst_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/de_gpst_triviality.json



## Chinese

python tree_triviality_gpst.py --model models/zh/gpst_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_gpst_triviality.json
python tree_triviality_gpst.py --model models/zh/gpst_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_gpst_triviality.json
python tree_triviality_gpst.py --model models/zh/gpst_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_gpst_triviality.json
#
#
### Dyck-u
#### val
python tree_triviality_gpst.py --model models/dyckkm/gpst_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_gpst_triviality_val.json
#### gen
python tree_triviality_gpst.py --model models/dyckkm/gpst_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_gpst_triviality_gen.json



## Dyck-1
### val
python tree_triviality_gpst.py --model models/dyckkm/gpst_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_gpst_triviality_val.json
### gen
python tree_triviality_gpst.py --model models/dyckkm/gpst_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_gpst_triviality_gen.json

## Dyck-2
python tree_triviality_gpst.py --model models/dyckkm/gpst_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_gpst_triviality_val.json
### gen
python tree_triviality_gpst.py --model models/dyckkm/gpst_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_gpst_triviality_gen.json

## Dyck-64
python tree_triviality_gpst.py --model models/dyckkm/gpst_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_gpst_triviality_val.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_gpst_triviality_val.json
### gen
python tree_triviality_gpst.py --model models/dyckkm/gpst_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_gpst_triviality_gen.json
python tree_triviality_gpst.py --model models/dyckkm/gpst_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_gpst_triviality_gen.json

############################
########### UDGN ###########
############################

## English
python tree_triviality_udgn.py --model models/en/udgn_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_udgn_triviality.json
python tree_triviality_udgn.py --model models/en/udgn_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_udgn_triviality.json
python tree_triviality_udgn.py --model models/en/udgn_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_udgn_triviality.json


## German
python tree_triviality_udgn.py --model models/de/udgn_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/de_udgn_triviality.json
python tree_triviality_udgn.py --model models/de/udgn_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/de_udgn_triviality.json
python tree_triviality_udgn.py --model models/de/udgn_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/ --outfile results/de_udgn_triviality.json



## Chinese

python tree_triviality_udgn.py --model models/zh/udgn_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_udgn_triviality.json
python tree_triviality_udgn.py --model models/zh/udgn_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_udgn_triviality.json
python tree_triviality_udgn.py --model models/zh/udgn_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_udgn_triviality.json


## Dyck-u
### val
python tree_triviality_udgn.py --model models/dyckkm/udgn_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_udgn_triviality_val.json
### gen
python tree_triviality_udgn.py --model models/dyckkm/udgn_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_udgn_triviality_gen.json



## Dyck-1
### val
python tree_triviality_udgn.py --model models/dyckkm/udgn_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_udgn_triviality_val.json
### gen
python tree_triviality_udgn.py --model models/dyckkm/udgn_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_udgn_triviality_gen.json

## Dyck-2
python tree_triviality_udgn.py --model models/dyckkm/udgn_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_udgn_triviality_val.json
### gen
python tree_triviality_udgn.py --model models/dyckkm/udgn_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_udgn_triviality_gen.json

## Dyck-64
python tree_triviality_udgn.py --model models/dyckkm/udgn_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_udgn_triviality_val.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_udgn_triviality_val.json
### gen
python tree_triviality_udgn.py --model models/dyckkm/udgn_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_udgn_triviality_gen.json
python tree_triviality_udgn.py --model models/dyckkm/udgn_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_udgn_triviality_gen.json


############################
############ SF ############
############################

### English
python tree_triviality_sf.py --model models/en/sf_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_sf_triviality.json
python tree_triviality_sf.py --model models/en/sf_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_sf_triviality.json
python tree_triviality_sf.py --model models/en/sf_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_sf_triviality.json
#
#
### German
python tree_triviality_sf.py --model models/de/sf_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/de_sf_triviality.json
python tree_triviality_sf.py --model models/de/sf_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/de_sf_triviality.json
python tree_triviality_sf.py --model models/de/sf_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/de_sf_triviality.json
#
#
#
### Chinese
#
python tree_triviality_sf.py --model models/zh/sf_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_sf_triviality.json
python tree_triviality_sf.py --model models/zh/sf_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_sf_triviality.json
python tree_triviality_sf.py --model models/zh/sf_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_sf_triviality.json
#
#
### Dyck-u
#### val
python tree_triviality_sf.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sf_triviality_val.json
#### gen
python tree_triviality_sf.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sf_triviality_gen.json
#
#
#
### Dyck-1
#### val
python tree_triviality_sf.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sf_triviality_val.json
#### gen
python tree_triviality_sf.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sf_triviality_gen.json
#
### Dyck-2
python tree_triviality_sf.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sf_triviality_val.json
#### gen
python tree_triviality_sf.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sf_triviality_gen.json
#
### Dyck-64
python tree_triviality_sf.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sf_triviality_val.json
python tree_triviality_sf.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sf_triviality_val.json
#### gen
python tree_triviality_sf.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sf_triviality_gen.json
python tree_triviality_sf.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sf_triviality_gen.json


### English
python tree_triviality_sfdep.py --model models/en/sf_1/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_sfdep_triviality.json
python tree_triviality_sfdep.py --model models/en/sf_2/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_sfdep_triviality.json
python tree_triviality_sfdep.py --model models/en/sf_3/step_523000/model/ --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/ --outfile results/en_sfdep_triviality.json
#
#
### German
python tree_triviality_sfdep.py --model models/de/sf_1/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/de_sfdep_triviality.json
python tree_triviality_sfdep.py --model models/de/sf_2/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/de_sfdep_triviality.json
python tree_triviality_sfdep.py --model models/de/sf_3/step_506000/model/ --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K// --outfile results/de_sfdep_triviality.json
#
#
#
### Chinese
#
python tree_triviality_sfdep.py --model models/zh/sf_1/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_sfdep_triviality.json
python tree_triviality_sfdep.py --model models/zh/sf_2/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_sfdep_triviality.json
python tree_triviality_sfdep.py --model models/zh/sf_3/step_473000/model/ --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/ --outfile results/zh_sfdep_triviality.json
#
#
### Dyck-u
#### val
python tree_triviality_sfdep.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sfdep_triviality_val.json
#### gen
python tree_triviality_sfdep.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/ --outfile results/dyck-u_sfdep_triviality_gen.json
#
#
#
### Dyck-1
#### val
python tree_triviality_sfdep.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sfdep_triviality_val.json
#### gen
python tree_triviality_sfdep.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/ --outfile results/dyck-k1_sfdep_triviality_gen.json
#
### Dyck-2
python tree_triviality_sfdep.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sfdep_triviality_val.json
#### gen
python tree_triviality_sfdep.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/ --outfile results/dyck-k2_sfdep_triviality_gen.json
#
### Dyck-64
python tree_triviality_sfdep.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sfdep_triviality_val.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sfdep_triviality_val.json
#### gen
python tree_triviality_sfdep.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sfdep_triviality_gen.json
python tree_triviality_sfdep.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/ --outfile results/dyck-k64_sfdep_triviality_gen.json


cat results/dyck-*triv*val* > results/all_dyck_trivialities_val.json
cat results/dyck-*triv*gen* > results/all_dyck_trivialities_gen.json
cat results/??_*triv* > results/all_natlang_trivialities.json


