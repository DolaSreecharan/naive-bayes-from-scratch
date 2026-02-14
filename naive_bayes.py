import csv
import math

with open('data/data.csv') as obj:
    reader = csv.DictReader(obj)
    data = list(reader)

ignore_words = {'in','and','was','or','with','from','to','for','the','you'}

vocabulary = set()
total_samples = 0

#spam - model
spam_model_char = set() # - words contain in spam model
spam_model_samples = 0
spam_model_vocabulary = {}
prob_spam_model_words = {}

#Notspam - model
not_spam_model_char = set() # - words contain in not spam model
not_spam_model_samples = 0
not_spam_model_vocabulary = {}
prob_not_spam_model_words = {}

for i in data:
    total_samples+=1
    #email = i['email_text'].split()
    email = []
    for j in i['email_text'].split():
        word = j.lower()
        if word not in ignore_words:
            vocabulary.add(word)
            if i['label'] == 'spam': #if word belongs to spam then it add to spam_model_chars else add to not_spam_char ,in future we only count words with respective their models(ex: if we are in spam model the word come in is spam then we count ,if word related to not spam we not count)
                spam_model_char.add(word)
            else:
                not_spam_model_char.add(word)

            # adding +1 if word else intialize with 0 ,if word not in spam or not-spam intialize with 0 because both classes data should contain same words
            # but words count depends on their respective classes.
            if i['label'] == 'spam':
                if  word in spam_model_vocabulary:
                    #ONLY INCREMENT MODEL RELATED WORDS
                    if word in spam_model_char:
                        spam_model_vocabulary[word]+=1
                #NON RELATED WORDS ALSO INCLUDE TO MAKE ALL WORDS CONTAIN IN(VOCABULARY,SPAM_VOCABULARY,NOT_SPAM_VOCABULARY) BUT NOT INCREMENTED
                else:
                    spam_model_vocabulary[word] = 0

                #ADDING WORD IN NOT_SPAM TO MAKE ALL VOCABULARIES CONTAIN ALL WORDS
                if word not in not_spam_model_vocabulary:
                    not_spam_model_vocabulary[word] = 0
                #spam_model_char.append(word)
            else:
                if word in not_spam_model_vocabulary:
                    if word in not_spam_model_char:
                        not_spam_model_vocabulary[word] += 1
                else:
                    not_spam_model_vocabulary[word] = 0

                if word not in spam_model_vocabulary:
                    spam_model_vocabulary[word] = 0
                #not_spam_model_char.append(word)
    if i['label'] == 'spam':
        spam_model_samples += 1
    else:
        not_spam_model_samples += 1

#PROABILITY OF EACH MODEL W.R.T EXPERIMENT - SCALAR VAL
prob_spam_model = spam_model_samples/total_samples
prob_not_spam_model = not_spam_model_samples/total_samples

#incldue all words count ,we add +1 word to all words to make words with 0 val to +1 ,(we add +1 to all words in model)
spam_total_words = 0
not_spam_total_words = 0

#ADDING +1 TO ALL (LAPLACE SMOOTHING)
for keys in spam_model_vocabulary.keys():
    spam_model_vocabulary[keys]+=1
    not_spam_model_vocabulary[keys]+=1

spam_total_words = sum(spam_model_vocabulary.values())
not_spam_total_words = sum(not_spam_model_vocabulary.values())


#PROBABILITY OF EACH WORD WITH RESPECTIVE THEIR MODELS
for key in spam_model_vocabulary.keys():
    prob_spam_model_words[key] = spam_model_vocabulary[key]/spam_total_words
    prob_not_spam_model_words[key] = not_spam_model_vocabulary[key]/not_spam_total_words



#STEP 1: FORMULA = P(SPAM (0R) NOT-SPAM)* ∑P(WORD|SPAM(OR)NOT-SPAM)   ->SUBSTITUTING PROBS OF EACH WORD W.R.T MODELS PLUS PROB OF MODEL = UPDATED
#STEP 2: APPLY -LOG TO PROB OF EVERY WORD OF MODEL AND MODEL
#STEP 3: APPLY EXP,EXP(-(-LOG)) TO CONVERT BACK TO PROBABILITY SPACE
#STEP 4: NORMALIZE THESE VALUES, NOW THESE ARE TRUE PROBABILITIES(spam_prob+not_spam_prob = 1)
#We use log because multiplying many small probabilities gives us probability but this cause numerical underflow and loss of information;
#log converts products into sums, making computation stable while preserving relative evidence.
#We use exp later to return to probability space.
spam_score_to_cls_prob = math.exp(-(-math.log(prob_spam_model) + sum([-math.log(i) for i in prob_spam_model_words.values()])))
not_spam_score_to_cls_prob = math.exp(-(-math.log(prob_not_spam_model) + sum([-math.log(i) for i in prob_not_spam_model_words.values()])))

#probabilities
spam_confidence = spam_score_to_cls_prob/(spam_score_to_cls_prob + not_spam_score_to_cls_prob)
not_spam_confidence = not_spam_score_to_cls_prob/(spam_score_to_cls_prob + not_spam_score_to_cls_prob)

#test data
all_mails = [] #ALL MAILS
all_mails_result = [] #THEIR ACTUAL OUTCOME

#EACH MODEL PROBABILITIES W.R.T TO EACH TEST SAMPLE
spam_prob = []
not_spam_prob = []

with open('data/test_data.csv') as obj:
    reader = csv.DictReader(obj)
    for i in reader:
        all_mails.append(i['email_text'])
        all_mails_result.append(i['label'])

for n,j in enumerate(all_mails):
    tockens = []
    for i in j.split():
        if i.lower() not in ignore_words:
            tockens.append(i.lower())

    #applying naive bayes
    #ORIGINAL = P(SPAM (0R) NOT-SPAM)) + ∑P(WORD|SPAM(OR)NOT-SPAM)
    #FORMULA WITH -LOG = -log(P(SPAM (0R) NOT-SPAM)) + ∑-log(P(WORD|SPAM(OR)NOT-SPAM))   ->SUBSTITUTING PROBS OF EACH WORD W.R.T MODELS PLUS PROB OF MODEL = UPDATED
    spam_loss_score = -math.log(prob_spam_model)
    #SPAM LOSS SCORE -> PROBS CONVERTED TO -LOG (NOTHING BUT LOSS SCORE)
    #THESE ARE PROBABILITY OF MODEL PLUS PROB OF EACH WORD W.R.T TO MODEL GIVES US FORMULA
    not_spam_loss_score = -math.log(prob_not_spam_model)

    #WORDS PROBS W.R.T THEIR MODELS WE DID IN TRAINING WE ALREADY KNOW IT IS GIVING WORD AND TAKING IT'S PROB FROM MODELS
    for i in tockens:
        spam_loss_score += -math.log(prob_spam_model_words[i])
        not_spam_loss_score += -math.log(prob_not_spam_model_words[i])

    #exp is undoing what - log did,so we convert back to probability space
    #probability
    #→ -log -> loss space
    #→ sum losses
    #→ exp(−loss) -> probability space
    #→ normalize -> final probabilities

    total = math.exp(-spam_loss_score) + math.exp(-not_spam_loss_score)
    spam_prob_each_samp = math.exp(-spam_loss_score) / total
    not_spam_prob_each_samp = math.exp(-not_spam_loss_score) / total

    #print(f'{n} - spam-score',spam_prob_each_samp,'not_spam_score',not_spam_prob_each_samp)
    spam_prob.append(spam_prob_each_samp)
    not_spam_prob.append(not_spam_prob_each_samp)

#bins - ranges of probability space
#belonged sample come under it
binA_limit = (0.0, 0.33)
under_binA = [] #all samples probs come under this bin(it's length gives how many come under it)
binA_correct = 0 #no of correct predicted

binB_limit = (0.33, 0.66)
under_binB = []
binB_correct = 0

binC_limit = (0.66, 1.0)
under_binC = []
binC_correct = 0


#we can apply bins for any classes(spam or not spam) and do calculation because both prob saying same result - present spam model
#because example spam_prob = 0.6 ,not_spam = 0.4 -> if you take anything both saying result,if one is less opposite is result

for i,prob in enumerate(spam_prob):
    #TAKE EACH
    if binA_limit[0]<= prob < binA_limit[1]:
        under_binA.append(prob)
        if all_mails_result[i]=='spam': #knowing predicted outcome==actual outcome,if correct +1
            binA_correct+=1
    elif binB_limit[0] <= prob < binB_limit[1]:
        under_binB.append(prob)
        if all_mails_result[i]=='spam':
            binB_correct+=1
    else:
        if binC_limit[0] <= prob <= binC_limit[1]:
            under_binC.append(prob)
            if all_mails_result[i]=='spam':
                binC_correct+=1
print('BIN-A CORRECT-',binA_correct,'BIN-B CORRECT-',binB_correct,'BIN-C CORRECT',binC_correct)
print('BIN-A TOTAL-',len(under_binA),'BIN-B TOTAL-',len(under_binB),'BIN-C TOTAL',len(under_binC))

#GOES INTO BIN IF THERE IS AT LEAST ONE SAMPLE UNDER IT
if len(under_binA):
    #AVERAGE BIN PROBABILITY = SUM OF PROBS UNDER BIN/(TOTAL NUMBER OF PROBS UNDER BIN)
    avg_binA_prob = sum(under_binA)/len(under_binA)
    #BIN EFFICIENCY = NO OF CORRECTLY PREDICTED SAMPLES/TOTAL NO OF SAMPLES
    binA_efficiency = binA_correct / len(under_binA)

    if binA_efficiency > avg_binA_prob:
        print("BIN A under confident")
    else:
        print("BIN A over confident")
if len(under_binB):
    avg_binB_prob = sum(under_binB) / len(under_binB)
    binB_efficiency = binB_correct / len(under_binB)

    if binB_efficiency > avg_binB_prob:
        print("BIN B under confident")
    else:
        print("BIN B over confident")
if len(under_binC):
    avg_binC_prob = sum(under_binC) / len(under_binC)
    binC_efficiency = binC_correct / len(under_binC)
    if binC_efficiency > avg_binC_prob:
        print("BIN C under confident")
    else:
        print("BIN C over confident")



