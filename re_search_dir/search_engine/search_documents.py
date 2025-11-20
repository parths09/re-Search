from django.shortcuts import render

# Create your views here.
import json
from es_model_3 import docSearchModel
from utils import get_docs_dict
import pandas as pd

def retrieve_docs(query:str):
    model = docSearchModel()

    docs_data = None
    for index_name in ["docsbm25", "docstfidf"]:

        # if es_model.es.indices.exists(index=index_name):
        #     es_model.es.indices.delete(index=index_name)
        #     print(f"Deleted existing index: {index_name}")

        if not model.es.indices.exists(index=index_name):

            model.create_index(index_name)

            if docs_data is None:
                data = pd.read_csv("../arXiv-DataFrame.csv",index_col=0)
                data_cs = data[data["Primary Category"].apply(lambda x:x[:2])=="cs"]
                docs_data = get_docs_dict(directory="../preprocessed_docs", max_docs=None,df=data_cs) #load only once
                
            model.index_docs(index_name, docs_data)

        else:
            print(f"{index_name} INDEX already exists !!!")

    while True:
        print("\n=== doc Search ===")
        print("1. Search using BM25")
        print("2. Search using TF-IDF")
        print("3. Search using Field Search")
        print("4. Search using Boolean Querying")
        print("5. For query autocomplete")
        print("6. Exit")
        
        choice = input("Enter your choice (1-6): ").strip()
        
        if choice == '6':
            break
        
        if choice in ['1', '2', '3', '4', '5']:
            if choice=='5':
                query = input("Enter incomplete query: ").strip()
                try:
                    num_results = int(input("Number of results (default 5): ") or "5")
                except ValueError:
                    num_results = 5
                results = model.suggest_queries(query, num_results)
                print("Suggestions:")
                for i in results:
                    print('   ',i)
            elif choice=='3':
                title = input("Enter search title ("" if N/A): ").strip()
                body = input("Enter search body ("" if N/A): ").strip()
                author = input("Enter search author ("" if N/A): ").strip()
                model_ = input("model (6. BM25 or 7. TF-IDF): ").strip()
                m_name= 'BM25' if model_==6 else "TF-IDF"
                try:
                    num_results = int(input("Number of results (default 10): ") or "10")
                except ValueError:
                    num_results = 10
                results = model.query_data_field_search(title, body, author, model_, num_results)
                print(f"\nField Search Results for 'title: {title}; body: {body}; author: {author}; model: {m_name}':")
                for i, hit in enumerate(results, 1):
                    result = hit['_source']
                    print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
                    print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
                    print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
                    print(f"   Highlight-abstract: {hit.get('highlight', {}).get('abstract', [""])[0]}")
                    print(f"   Link: {result.get('link', 'N/A')}")
                    print()
            elif choice=='4':
                query = input("Enter boolean search query (use AND, OR, NOT): ").strip()
                model_ = input("model (6. BM25 or 7. TF-IDF): ").strip()
                try:
                    num_results = int(input("Number of results (default 10): ") or "10")
                except ValueError:
                    num_results = 10
                results = model.query_data_bool(query,model_,num_results)
                print(f"\nBoolean Query Results for '{query}':")
                for i, hit in enumerate(results, 1):
                    result = hit['_source']
                    print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
                    print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
                    print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
                    print(f"   Highlight-abstract: {hit.get('highlight', {}).get('abstract', [""])[0]}")
                    print(f"   Link: {result.get('link', 'N/A')}")
                    print()
            else:
                query = input("Enter search query: ").strip()
                try:
                    num_results = int(input("Number of results (default 10): ") or "10")
                except ValueError:
                    num_results = 10
                
                expansion = 0  # 0: No expansion, 1: Synonyms, 2: Embedding
                
                if choice == '1':
                    try:
                        print("Expansion (default 0):\n" \
                        "0. No expansion\n" \
                        "1. Synonyms\n" \
                        "2. Embedding\n")
                        expansion = int(input("Enter your choice (0-2): ").strip())
                    except ValueError:
                        expansion = 0
                    results = model.query_data_bm25(query, num_results,expansion=expansion)
                    print(f"\nBM25 Results for '{query}':")

                elif choice=='2':
                    try:
                        print("Expansion (default 0):\n" \
                        "0. No expansion\n" \
                        "1. Synonyms\n" \
                        "2. Embedding\n")
                        expansion = int(input("Enter your choice (0-2): ").strip())
                    except ValueError:
                        expansion = 0
                    results = model.query_data_tfidf(query, num_results,expansion=expansion)
                    print(f"\nTF-IDF Results for '{query}':")
                # elif choice=='3':
                    
                # elif choice=='4':
                #     results = model.query_data_bool(query, num_results)
                #     print(f"\nBM25 Results for '{query}':")
                
                for i, hit in enumerate(results, 1):
                    result = hit['_source']
                    print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
                    print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
                    print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
                    print(f"   Highlight-abstract: {hit.get('highlight', {}).get('abstract', [""])[0]}")
                    print(f"   Link: {result.get('link', 'N/A')}")
                    print()


if __name__ == "__main__":
    retrieve_docs("machine learning")