S=/private/tmp/claude-501/s/004538793312/scratchpad/ccl; J=$S/jobs.txt; : > $J
add(){ echo "$1 $2 $3 $4 $5 $6 $7" >> $J; }
A=drawer-open-v3; B=pick-place-v3; Cc=compo-draweropen-pickplace
for t in "A $A 10000" "B $B 20000"; do set -- $t; n=$1; tk=$2; b=$3
 for i in 0 1 2 3 4 5; do add collect $tk noisy 40 $((b+i*40)) 120 ${n}_train_noisy_$i; done
 for i in 0 1; do add collect $tk expert 50 $((b+400+i*50)) 250 ${n}_train_expert_$i; done
 add collect $tk random 60 $((b+600)) 100 ${n}_train_random_0
 add collect $tk noisy 40 $((b+700)) 120 ${n}_val_noisy_0
 add collect $tk expert 20 $((b+800)) 250 ${n}_val_expert_0
done
for i in 0 1; do add collect $Cc expert 50 $((30000+i*50)) 250 C_test_expert_$i; add collect $Cc noisy 50 $((30200+i*50)) 200 C_test_noisy_$i; done
add collect $Cc noisy 40 31000 200 C_fewshot_noisy_0; add collect $Cc expert 20 31100 250 C_fewshot_expert_0; add collect $Cc noisy 20 32000 200 C_fsval_noisy_0
add branch $A x 30 40000 250 A_branch; add branch $B x 30 41000 250 B_branch; add branch $Cc x 15 42000 250 C_branch
