## English
export PYTHONPATH=$PYTHONPATH:$(pwd)

#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/alm_1/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/roberta_1/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/roberta_1/step_230000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/gpst_1/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/gpst_2/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/gpst_3/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/udgn_1/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/udgn_2/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/udgn_3/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/sf_1/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/sf_2/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/
#python blimp-eval/run_BLiMP_exps.py --lang en --model models/en/sf_3/step_523000/model/ --batch_size 32 --tokenizer_name tokenizers/en_babylm_BPE10K/

## German
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/alm_1/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/roberta_1/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/roberta_1/step_250000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/gpst_1/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/gpst_2/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/gpst_3/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/udgn_1/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/udgn_2/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/udgn_3/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/sf_1/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/sf_2/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang de --model models/de/sf_3/step_506000/model/ --batch_size 32 --tokenizer_name tokenizers/german_babylm_10K/


## Chinese
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/alm_1/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/roberta_1/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/roberta_1/step_120000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/gpst_1/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/gpst_2/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/gpst_3/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/udgn_1/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/udgn_2/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/udgn_3/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/sf_1/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/sf_2/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/
#python blimp-eval/run_BLiMP_exps.py --lang zh --model models/zh/sf_3/step_473000/model/ --batch_size 32 --tokenizer_name tokenizers/chinese_babylm_10K/



## Dyck-u
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/alm_u_1/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/roberta_u_m7_1/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/udgn_u_m7_1/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/udgn_u_m7_2/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/udgn_u_m7_3/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/gpst_u_m7_1/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/gpst_u_m7_2/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/gpst_u_m7_3/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/sf_u_m7_1/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/sf_u_m7_2/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/
python blimp-eval/run_dyckBLiMP_u_exps.py --model models/dyckkm/sf_u_m7_3/step_160000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_u_berttok/


## Dyck-1
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/alm_k1_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/roberta_k1_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k1_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k1_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k1_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k1_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k1_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k1_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k1_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k1_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k1_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_1_berttok/


## Dyck-2
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/alm_k2_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/roberta_k2_m7_1/step_191000/model/ --batch_size 3642 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k2_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k2_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k2_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k2_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k2_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k2_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k2_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k2_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k2_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_2_berttok/

## Dyck-64
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/alm_k64_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/roberta_k64_m7_1/step_191000/model/ --batch_size 128 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k64_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k64_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/udgn_k64_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k64_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k64_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/gpst_k64_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k64_m7_1/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k64_m7_2/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/
python blimp-eval/run_dyckBLiMP_exps.py --model models/dyckkm/sf_k64_m7_3/step_191000/model/ --batch_size 64 --tokenizer_name tokenizers/dyck_64_berttok/

