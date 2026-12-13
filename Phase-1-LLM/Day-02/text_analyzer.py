import re 
from collections import Counter

import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt_tab')
nltk.download('stopwords')


text = """
Artificial Intelligence is growing rapidly.
Machine Learning is an important part of AI.
Generative AI is transforming the world.
Artificial Intelligence is useful in many industries.
"""

#  1  twxt cleaning
clean_text = text.lower()
clean_text = re.sub(r'[^\w\s]', '', clean_text)

tokens = word_tokenize(clean_text)

#  2  remove stopwords
stop_words = set(stopwords.words('english'))

filtered_tokens = [token for token in tokens if token not in stop_words]



# word frequency analysis

word_frequency = Counter(filtered_tokens)

# 3  TF-IDF analysis

sentences = [
    sentence.strip() for sentence in text.split('.') if sentence.strip()
]



vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(sentences)


# 6. Results
print("Original Text:")
print(text)

print("\nTokens:")
print(tokens)

print("\nFiltered Tokens:")
print(filtered_tokens)


print("\nTotal Words:", len(tokens))

print("\nUnique Words:", len(set(tokens)))

print("\nWord Frequency:")
print(word_frequency.most_common())

print("\nTF-IDF Vocabulary:")
print(vectorizer.get_feature_names_out())

print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())




