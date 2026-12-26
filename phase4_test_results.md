# Phase 4 test results

Test set: 1032 unique messages (128 spam, 904 ham), never seen in training or model selection.
Model selected in Phase 3 by cross-validation: **Linear SVM**.

## Test metrics (spam is the positive class)

| model | accuracy | precision_spam | recall_spam | f1_spam | ham_blocked (FP) | spam_missed (FN) | f1_95%_CI | avg_precision |
|---|---|---|---|---|---|---|---|---|
| Baseline (always ham) | 0.876 | 0.000 | 0.000 | 0.000 | 0 | 128 | 0.000–0.000 | – |
| Naive Bayes | 0.985 | 0.983 | 0.898 | 0.939 | 2 | 13 | 0.904–0.968 | 0.966 |
| Logistic Regression | 0.985 | 0.945 | 0.938 | 0.941 | 7 | 8 | 0.906–0.969 | 0.986 |
| Linear SVM | 0.991 | 0.984 | 0.945 | 0.964 | 2 | 7 | 0.936–0.985 | 0.991 |

AP = average precision (area under the precision-recall curve). The CI is a 95% bootstrap interval over 1,000 resamples of the test set; overlapping intervals mean the difference between models is not reliable at this test-set size.

## Errors made by the selected model

Ham wrongly flagged as spam (false positives): 2

- `"Si.como no?!listened2the plaid album-quite gd&the new air1 which is hilarious-also boughtbraindancea comp.ofstuff on `
- `I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to  &lt;#`

Spam that got through (false negatives): 7 (closest to the decision boundary first, at most 10):

- `Sorry! U can not unsubscribe yet. THE MOB offer package has a min term of 54 weeks> pls resubmit request after expiry. R`
- `ASKED 3MOBILE IF 0870 CHATLINES INCLU IN FREE MINS. INDIA CUST SERVs SED YES. L8ER GOT MEGA BILL. 3 DONT GIV A SHIT. BAI`
- `Sorry I missed your call let's talk when you have the time. I'm on 07090201529`
- `Guess who am I?This is the first time I created a web page WWW.ASJESUS.COM read all I wrote. I'm waiting for your opinio`
- `Babe: U want me dont u baby! Im nasty and have a thing 4 filthyguys. Fancy a rude time with a sexy bitch. How about we g`
- `Hi this is Amy, we will be sending you a free phone number in a couple of days, which will give you an access to all the`
- `dating:i have had two of these. Only started after i sent a text to talk sport radio last week. Any connection do you th`

## Leakage check: why the original project scored 100%

| dataset | split | runs | test_rows_also_in_train | accuracy_mean | accuracy_std | f1_spam_mean | f1_spam_std |
|---|---|---|---|---|---|---|---|
| spam_dataset_1000.csv (original) | random split (duplicates leak) | 10 | 98% | 1.000 | 0.000 | 1.000 | 0.000 |
| spam_dataset_1000.csv (original) | group split (unseen messages only) | 9 | 0% | 0.866 | 0.209 | 0.895 | 0.164 |
| UCI SMS Spam Collection | random split (duplicates leak) | 10 | 11% | 0.990 | 0.003 | 0.963 | 0.010 |
| UCI SMS Spam Collection | group split (unseen messages only) | 10 | 0% | 0.991 | 0.003 | 0.966 | 0.010 |

## New hand-written messages (sanity check, not a metric)

| expected | predicted | spam_score | message |
|---|---|---|---|
| ham | ham | -1.010 | Can we reschedule the lab viva to Monday? |
| ham | ham | -1.220 | Mom, I'll be late, the bus is stuck in traffic |
| ham | spam | 0.000 | Your OTP for login is 482113. Do not share it with anyone. |
| ham | ham | -0.460 | Congratulations! Your internship offer letter is attached, please sign by Friday. |
| spam | spam | 1.020 | Click here to claim your free iPhone now!!! www.free-prizes.biz |
| spam | spam | 0.200 | URGENT: your bank account is suspended. Verify at secure-bank-login.net |
| spam | spam | 2.420 | You have been selected for a £2000 Tesco voucher. Text CLAIM to 80608 |
