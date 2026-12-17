import re
import nltk
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('punkt_tab')

from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.stem import WordNetLemmatizer
from autocorrect import spell
from string import punctuation

def average_word_length(txt):
    """
    Gather statistics about the text, primarily the average word length

    Parameters
    ----------
    txt : str

    Returns
    -------
    word_length : float
        Average word length in the text
    """
    #txt = re.subn(RE_REPEATS, '', txt)[0]
    txt = re.sub("\\s+"," ",txt)
    nw = len(txt.split())
    nc = len(txt) - nw +1
    avgw = nc / (nw + 1)
    return avgw

def to_lower(text:str):
    return text.lower()
    # return ' '.join([w.lower() for w in word_tokenize(text)])

stop_words = set(stopwords.words('english'))
def remove_stopwords(sentence):
    return ' '.join([w for w in word_tokenize(sentence) if not w in stop_words])

snowball_stemmer = SnowballStemmer('english')
def stemming(text):
    word_tokens = nltk.word_tokenize(text)
    stemmed_word = [snowball_stemmer.stem(word) for word in word_tokens]
    return " ".join(stemmed_word)

wordnet_lemmatizer = WordNetLemmatizer()
def lemmatize(text):
    """
    take string input and lemmatize the words.
    use WordNetLemmatizer to lemmatize the words.
    """
    word_tokens = nltk.word_tokenize(text)
    lemmatized_word = [wordnet_lemmatizer.lemmatize(word) for word in word_tokens]
    return (" ".join(lemmatized_word))

def decontracted(phrase):
    # specific
    phrase = re.sub(r"won\'t", "will not", phrase)
    phrase = re.sub(r"can\'t", "can not", phrase)

    # general
    phrase = re.sub(r"n\'t", " not", phrase)
    phrase = re.sub(r"\'re", " are", phrase)
    phrase = re.sub(r"\'s", " is", phrase)
    phrase = re.sub(r"\'d", " would", phrase)
    phrase = re.sub(r"\'ll", " will", phrase)
    phrase = re.sub(r"\'t", " not", phrase)
    phrase = re.sub(r"\'ve", " have", phrase)
    phrase = re.sub(r"\'m", " am", phrase)
    return phrase

def remove_numbers(text):
    """
    take string input and return a clean text without numbers.
    Use regex to discard the numbers.
    """
    output = ''.join(c for c in text if not c.isdigit())
    return output

def remove_punct(text):
    """
    take string input and clean string without punctuations.
    use regex to remove the punctuations.
    """
    # return re.sub(pattern = punctuation,repl=' ',string = text)
    return ''.join(c for c in text if c not in punctuation)

def remove_Tags(text):
    """
    take string input and clean string without tags.
    use regex to remove the html tags.
    """
    cleaned_text = re.sub('<[^<]+?>','', text)
    return cleaned_text

def sentence_tokenize(text):
    """
    take string input and return list of sentences.
    use nltk.sent_tokenize() to split the sentences.
    """
    sent_list=[]
    for w in nltk.sent_tokenize(text):
        sent_list.append(w)
    return sent_list

def autospell(text):
    """
    correct the spelling of the word.
    """
    spells = [spell(w) for w in (nltk.word_tokenize(text))]
    return " ".join(spells)

def preprocess_doc(s,keep_stopwords=False):
    '''define your function'''
    s = s.replace("\n"," ")
    s = s.lower()
    s = decontracted(s)
    s = remove_numbers(s)
    s = remove_punct(s)
    if(not keep_stopwords): s = remove_stopwords(s)
    s = lemmatize(s)
    return s

def preprocess(x:list[str],keep_stopwords=False):
    '''define your function'''
    # remove \n\ or replace them with space
    newlist = []
    for s in x:
        s = s.replace("\n"," ")
        s = s.lower()
        s = decontracted(s)
        s = remove_numbers(s)
        s = remove_punct(s)
        if(not keep_stopwords): s = remove_stopwords(s)
        s = lemmatize(s)
        newlist.append(s)
    return newlist