from django.shortcuts import render

# Create your views here.
import json
from es_model import MovieSearchModel
from utils import get_docs_dict

def retrieve_docs(query:str):
    model = MovieSearchModel()

    # deleting existing indices
    # for index_name in ["moviesbm25", "moviestfidf"]:
    #     if model.es.indices.exists(index=index_name):
    #         model.es.indices.delete(index=index_name)
    #         print(f"Deleted existing index: {index_name}")

    if(not(model.es.indices.exists(index="docsbm25") and model.es.indices.exists(index="docstfidf"))):
        docs_data = get_docs_dict(max_docs=None)
        print("RETREIVED DOCUMENT DATA",len(docs_data))
    else:
        docs_data = None
        
    for index_name in ["docsbm25", "docstfidf"]:
        if not model.es.indices.exists(index=index_name):
            model.create_index("docsbm25")
            model.create_index("docstfidf")
            
            model.index_docs("docsbm25", docs_data)
            model.index_docs("docstfidf", docs_data)
        else:
            print(f"{index_name} INDEX already exists !!!")

    # response = model.es.indices.analyze(
    #     index="moviesbm25",
    #     body={
    #         "analyzer": "custom_english_analyzer",
    #         "text": "running runs runner easily"
    #     }
    # )
    # tokens = [token['token'] for token in response['tokens']]
    # print(tokens)  # Expect stems like ["run", "run", "runner", "easili"]
    
    # Interactive search loop
    while True:
        print("\n=== Movie Search ===")
        print("1. Search using BM25")
        print("2. Search using TF-IDF")
        print("3. Exit")
        
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == '3':
            break
        
        if choice in ['1', '2']:
            query = input("Enter search query: ").strip()
            try:
                num_results = int(input("Number of results (default 10): ") or "10")
            except ValueError:
                num_results = 10
            
            if choice == '1':
                results = model.query_data_bm25(query, num_results)
                print(f"\nBM25 Results for '{query}':")
            else:
                results = model.query_data_tfidf(query, num_results)
                print(f"\nTF-IDF Results for '{query}':")
            
            for i, (result,hit) in enumerate(results, 1):
                print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
                print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
                print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
                print(f"   Link: {result.get('link', 'N/A')}")
                print()

retrieve_docs("machine learning")