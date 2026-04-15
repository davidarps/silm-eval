############################
########### GPST ###########
############################
### English
python tree_consistency_gpst.py --model1 models/en/gpst_1/step_523000/model/ --model2 models/en/gpst_2/step_523000/model/ --outfile results/en_gpst_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_gpst.py --model1 models/en/gpst_1/step_523000/model/ --model2 models/en/gpst_3/step_523000/model/ --outfile results/en_gpst_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_gpst.py --model1 models/en/gpst_2/step_523000/model/ --model2 models/en/gpst_3/step_523000/model/ --outfile results/en_gpst_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
#
### German
python tree_consistency_gpst.py --model1 models/de/gpst_1/step_506000/model/ --model2 models/de/gpst_2/step_506000/model/ --outfile results/de_gpst_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_gpst.py --model1 models/de/gpst_1/step_506000/model/ --model2 models/de/gpst_3/step_506000/model/ --outfile results/de_gpst_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_gpst.py --model1 models/de/gpst_2/step_506000/model/ --model2 models/de/gpst_3/step_506000/model/ --outfile results/de_gpst_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
#
### Chinese
python tree_consistency_gpst.py --model1 models/zh/gpst_1/step_473000/model/ --model2 models/zh/gpst_2/step_473000/model/ --outfile results/zh_gpst_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_gpst.py --model1 models/zh/gpst_1/step_473000/model/ --model2 models/zh/gpst_3/step_473000/model/ --outfile results/zh_gpst_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_gpst.py --model1 models/zh/gpst_2/step_473000/model/ --model2 models/zh/gpst_3/step_473000/model/ --outfile results/zh_gpst_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
#
### Dyck-u
#### val
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_u_m7_1/step_160000/model/ --model2 models/dyckkm/gpst_u_m7_2/step_160000/model/ --outfile results/dyck-u_gpst_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_u_m7_1/step_160000/model/ --model2 models/dyckkm/gpst_u_m7_3/step_160000/model/ --outfile results/dyck-u_gpst_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_u_m7_2/step_160000/model/ --model2 models/dyckkm/gpst_u_m7_3/step_160000/model/ --outfile results/dyck-u_gpst_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
##### gen
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_u_m7_1/step_160000/model/ --model2 models/dyckkm/gpst_u_m7_2/step_160000/model/ --outfile results/dyck-u_gpst_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_u_m7_1/step_160000/model/ --model2 models/dyckkm/gpst_u_m7_3/step_160000/model/ --outfile results/dyck-u_gpst_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_u_m7_2/step_160000/model/ --model2 models/dyckkm/gpst_u_m7_3/step_160000/model/ --outfile results/dyck-u_gpst_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
#
#
### Dyck-1
#### val
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k1_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k1_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k1_m7_2/step_191000/model/ --model2 models/dyckkm/gpst_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
#### gen
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k1_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k1_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k1_m7_2/step_191000/model/ --model2 models/dyckkm/gpst_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
#
#
### Dyck-2
#### val
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k2_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k2_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k2_m7_2/step_191000/model/ --model2 models/dyckkm/gpst_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
#### gen
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k2_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k2_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k2_m7_2/step_191000/model/ --model2 models/dyckkm/gpst_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
#
### Dyck-64
#### val
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k64_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k64_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k64_m7_2/step_191000/model/ --model2 models/dyckkm/gpst_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_gpst_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
#### gen
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k64_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k64_m7_1/step_191000/model/ --model2 models/dyckkm/gpst_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_gpst.py --model1 models/dyckkm/gpst_k64_m7_2/step_191000/model/ --model2 models/dyckkm/gpst_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_gpst_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/


############################
########### UDGN ###########
############################
## English
python tree_consistency_udgn.py --model1 models/en/udgn_1/step_523000/model/ --model2 models/en/udgn_2/step_523000/model/ --outfile results/en_udgn_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_udgn.py --model1 models/en/udgn_1/step_523000/model/ --model2 models/en/udgn_3/step_523000/model/ --outfile results/en_udgn_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_udgn.py --model1 models/en/udgn_2/step_523000/model/ --model2 models/en/udgn_3/step_523000/model/ --outfile results/en_udgn_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/

## German
python tree_consistency_udgn.py --model1 models/de/udgn_1/step_506000/model/ --model2 models/de/udgn_2/step_506000/model/ --outfile results/de_udgn_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_udgn.py --model1 models/de/udgn_1/step_506000/model/ --model2 models/de/udgn_3/step_506000/model/ --outfile results/de_udgn_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_udgn.py --model1 models/de/udgn_2/step_506000/model/ --model2 models/de/udgn_3/step_506000/model/ --outfile results/de_udgn_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/

## Chinese
python tree_consistency_udgn.py --model1 models/zh/udgn_1/step_473000/model/ --model2 models/zh/udgn_2/step_473000/model/ --outfile results/zh_udgn_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_udgn.py --model1 models/zh/udgn_1/step_473000/model/ --model2 models/zh/udgn_3/step_473000/model/ --outfile results/zh_udgn_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_udgn.py --model1 models/zh/udgn_2/step_473000/model/ --model2 models/zh/udgn_3/step_473000/model/ --outfile results/zh_udgn_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/

## Dyck-u
### val
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_u_m7_1/step_160000/model/ --model2 models/dyckkm/udgn_u_m7_2/step_160000/model/ --outfile results/dyck-u_udgn_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_u_m7_1/step_160000/model/ --model2 models/dyckkm/udgn_u_m7_3/step_160000/model/ --outfile results/dyck-u_udgn_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_u_m7_2/step_160000/model/ --model2 models/dyckkm/udgn_u_m7_3/step_160000/model/ --outfile results/dyck-u_udgn_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
### gen
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_u_m7_1/step_160000/model/ --model2 models/dyckkm/udgn_u_m7_2/step_160000/model/ --outfile results/dyck-u_udgn_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_u_m7_1/step_160000/model/ --model2 models/dyckkm/udgn_u_m7_3/step_160000/model/ --outfile results/dyck-u_udgn_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_u_m7_2/step_160000/model/ --model2 models/dyckkm/udgn_u_m7_3/step_160000/model/ --outfile results/dyck-u_udgn_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/


## Dyck-1
### val
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k1_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k1_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k1_m7_2/step_191000/model/ --model2 models/dyckkm/udgn_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
### gen
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k1_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k1_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k1_m7_2/step_191000/model/ --model2 models/dyckkm/udgn_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/


## Dyck-2
### val
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k2_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k2_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k2_m7_2/step_191000/model/ --model2 models/dyckkm/udgn_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
### gen
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k2_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k2_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k2_m7_2/step_191000/model/ --model2 models/dyckkm/udgn_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/

## Dyck-64
### val
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k64_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k64_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k64_m7_2/step_191000/model/ --model2 models/dyckkm/udgn_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_udgn_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
### gen
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k64_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k64_m7_1/step_191000/model/ --model2 models/dyckkm/udgn_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_udgn.py --model1 models/dyckkm/udgn_k64_m7_2/step_191000/model/ --model2 models/dyckkm/udgn_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_udgn_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/



############################
############ SF ############
############################

####### Constituency Trees
## English
python tree_consistency_sf.py --model1 models/en/sf_1/step_523000/model/ --model2 models/en/sf_2/step_523000/model/ --outfile results/en_sf_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_sf.py --model1 models/en/sf_1/step_523000/model/ --model2 models/en/sf_3/step_523000/model/ --outfile results/en_sf_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_sf.py --model1 models/en/sf_2/step_523000/model/ --model2 models/en/sf_3/step_523000/model/ --outfile results/en_sf_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
##
#### German
python tree_consistency_sf.py --model1 models/de/sf_1/step_506000/model/ --model2 models/de/sf_2/step_506000/model/ --outfile results/de_sf_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_sf.py --model1 models/de/sf_1/step_506000/model/ --model2 models/de/sf_3/step_506000/model/ --outfile results/de_sf_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_sf.py --model1 models/de/sf_2/step_506000/model/ --model2 models/de/sf_3/step_506000/model/ --outfile results/de_sf_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
#
### Chinese
python tree_consistency_sf.py --model1 models/zh/sf_1/step_473000/model/ --model2 models/zh/sf_2/step_473000/model/ --outfile results/zh_sf_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_sf.py --model1 models/zh/sf_1/step_473000/model/ --model2 models/zh/sf_3/step_473000/model/ --outfile results/zh_sf_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_sf.py --model1 models/zh/sf_2/step_473000/model/ --model2 models/zh/sf_3/step_473000/model/ --outfile results/zh_sf_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
#
### Dyck-u
#### val
python tree_consistency_sf.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_2/step_160000/model/ --outfile results/dyck-u_sf_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sf_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_u_m7_2/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sf_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
##### gen
python tree_consistency_sf.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_2/step_160000/model/ --outfile results/dyck-u_sf_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sf_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_u_m7_2/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sf_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
##
##
#### Dyck-1
##### val
python tree_consistency_sf.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k1_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
##### gen
python tree_consistency_sf.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k1_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
##
##
#### Dyck-2
##### val
python tree_consistency_sf.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k2_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
##### gen
python tree_consistency_sf.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k2_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
##
#### Dyck-64
##### val
python tree_consistency_sf.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k64_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sf_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
##### gen
python tree_consistency_sf.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sf.py --model1 models/dyckkm/sf_k64_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sf_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/

#### English
python tree_consistency_sfdep.py --model1 models/en/sf_1/step_523000/model/ --model2 models/en/sf_2/step_523000/model/ --outfile results/en_sfdep_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_sfdep.py --model1 models/en/sf_1/step_523000/model/ --model2 models/en/sf_3/step_523000/model/ --outfile results/en_sfdep_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
python tree_consistency_sfdep.py --model1 models/en/sf_2/step_523000/model/ --model2 models/en/sf_3/step_523000/model/ --outfile results/en_sfdep_consistency.json --dataset data/en/test.txt --tokenizer tokenizers/en_babylm_BPE10K/
##
#### German
python tree_consistency_sfdep.py --model1 models/de/sf_1/step_506000/model/ --model2 models/de/sf_2/step_506000/model/ --outfile results/de_sfdep_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_sfdep.py --model1 models/de/sf_1/step_506000/model/ --model2 models/de/sf_3/step_506000/model/ --outfile results/de_sfdep_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
python tree_consistency_sfdep.py --model1 models/de/sf_2/step_506000/model/ --model2 models/de/sf_3/step_506000/model/ --outfile results/de_sfdep_consistency.json --dataset data/de/test.txt --tokenizer tokenizers/german_babylm_10K/
#
### Chinese
python tree_consistency_sfdep.py --model1 models/zh/sf_1/step_473000/model/ --model2 models/zh/sf_2/step_473000/model/ --outfile results/zh_sfdep_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_sfdep.py --model1 models/zh/sf_1/step_473000/model/ --model2 models/zh/sf_3/step_473000/model/ --outfile results/zh_sfdep_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
python tree_consistency_sfdep.py --model1 models/zh/sf_2/step_473000/model/ --model2 models/zh/sf_3/step_473000/model/ --outfile results/zh_sfdep_consistency.json --dataset data/zh/test.txt --tokenizer tokenizers/chinese_babylm_10K/
#
### Dyck-u
#### val
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_2/step_160000/model/ --outfile results/dyck-u_sfdep_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sfdep_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_u_m7_2/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sfdep_consistency_val.json --dataset data/dyckkm/underspec_100000000.dev.json --tokenizer tokenizers/dyck_u_berttok/
##### gen
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_2/step_160000/model/ --outfile results/dyck-u_sfdep_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_u_m7_1/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sfdep_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_u_m7_2/step_160000/model/ --model2 models/dyckkm/sf_u_m7_3/step_160000/model/ --outfile results/dyck-u_sfdep_consistency_gen.json --dataset data/dyckkm/underspec_100000000.test.json --tokenizer tokenizers/dyck_u_berttok/
##
##
#### Dyck-1
##### val
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k1_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.dev.json --tokenizer tokenizers/dyck_1_berttok/
##### gen
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_2/step_191000/model/ --outfile results/dyck-k1_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k1_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k1_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k1_m7_3/step_191000/model/ --outfile results/dyck-k1_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k1_m7_100000000.test.json --tokenizer tokenizers/dyck_1_berttok/
##
##
#### Dyck-2
##### val
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k2_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.dev.json --tokenizer tokenizers/dyck_2_berttok/
##### gen
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_2/step_191000/model/ --outfile results/dyck-k2_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k2_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k2_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k2_m7_3/step_191000/model/ --outfile results/dyck-k2_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k2_m7_100000000.test.json --tokenizer tokenizers/dyck_2_berttok/
##
#### Dyck-64
##### val
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k64_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sfdep_consistency_val.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.dev.json --tokenizer tokenizers/dyck_64_berttok/
##### gen
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_2/step_191000/model/ --outfile results/dyck-k64_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k64_m7_1/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/
python tree_consistency_sfdep.py --model1 models/dyckkm/sf_k64_m7_2/step_191000/model/ --model2 models/dyckkm/sf_k64_m7_3/step_191000/model/ --outfile results/dyck-k64_sfdep_consistency_gen.json --dataset data/dyckkm/dyckkm_k64_m7_100000000.test.json --tokenizer tokenizers/dyck_64_berttok/



cat results/??_*cons* > results/all_natlang_consistencies.json

cat results/dyck*cons*val* > results/all_dyck_consistencies_val.json
cat results/dyck*cons*gen* > results/all_dyck_consistencies_gen.json



