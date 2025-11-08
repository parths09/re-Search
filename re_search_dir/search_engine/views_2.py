from django.shortcuts import render

# Create your views here.
import json
from es_model_2 import docSearchModel
from utils import get_docs_dict
import numpy as np

def mmr_rerank(results, model:docSearchModel, lambda_param: float):
    """
    Re-rank search results using Maximum Marginal Relevance (MMR).

    :param results: List of search hits, each having a '_score' and an 'id' or identifier.
    :param lambda_param: Balance factor between relevance and diversity (0 <= lambda <= 1).
    :param get_vector: A function that takes a result and returns a vector embedding (np.array).
    :param top_k: Number of results to return after reranking.
    :return: List of reranked results.
    """
    if len(results) == 0:
        return []

    selected_indices = []
    candidate_indices = list(range(len(results)))

    # Extract and normalize relevance scores
    relevance_scores = np.array([hit['_score'] for hit in results])
    # if relevance_scores.max() > 0:
    #     relevance_scores = relevance_scores / relevance_scores.max()

    # Select the most relevant result first
    first_idx = np.argmax(relevance_scores)
    selected_indices.append(first_idx)
    candidate_indices.remove(first_idx)

    while len(selected_indices) < len(results):
        mmr_scores = []
        # print("RUN",len(selected_indices))
        for idx in candidate_indices:
            hit = results[idx]
            sim_to_query = relevance_scores[idx]
            sim_to_all = model.more_like_this_query('docsbm25',hit['_id'],100)
            sim_to_selected = [sim_to_all.get(results[x]['_id'],0) for x in selected_indices]
            mmr_score = lambda_param * sim_to_query - (1 - lambda_param) * max(sim_to_selected)
            mmr_scores.append((mmr_score, idx))
            # print(hit['_id'],sim_to_all)
            # print(sim_to_selected)

        mmr_scores.sort(key=lambda x: x[0], reverse=True)
        selected_indices.append(mmr_scores[0][1])
        candidate_indices.remove(mmr_scores[0][1])
    # print("RERANKED:",selected_indices)
    reranked_results = [results[i] for i in selected_indices]
    return reranked_results

def retrieve_docs(query:str):
    model = docSearchModel()

    # deleting existing indices
    for index_name in ["docsbm25", "docstfidf"]:
        if model.es.indices.exists(index=index_name):
            model.es.indices.delete(index=index_name)
            print(f"Deleted existing index: {index_name}")

    if(not(model.es.indices.exists(index="docsbm25") and model.es.indices.exists(index="docstfidf"))):
        docs_data = get_docs_dict(max_docs=50)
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

    similar_docs = model.more_like_this_query('docsbm25',50,size=10)
    print(similar_docs)

    while True:
        print("\n=== doc Search ===")
        print("1. Search using BM25")
        print("2. Search using TF-IDF")
        print("3. Search using Field Search")
        print("4. Search using Boolean Querying")
        print("5. Exit")
        
        choice = input("Enter your choice (1-5): ").strip()
        
        if choice == '5':
            break
        
        if choice in ['1', '2', '3', '4']:
            # if choice!='3':
            if choice=='3':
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
                    print(f"   Link: {result.get('link', 'N/A')}")
                    print()
            else:
                query = input("Enter search query: ").strip()
                try:
                    num_results = int(input("Number of results (default 10): ") or "10")
                except ValueError:
                    num_results = 10
                
                if choice == '1':
                    results = model.query_data_bm25(query, num_results)
                    print(f"\nBM25 Results for '{query}':")
                elif choice=='2':
                    results = model.query_data_tfidf(query, num_results)
                    print(f"\nTF-IDF Results for '{query}':")                    
                # elif choice=='4':
                #     results = model.query_data_bool(query, num_results)
                #     print(f"\nBM25 Results for '{query}':")

                results = mmr_rerank(results,model,lambda_param=0.8)
                for i, hit in enumerate(results, 1):
                    result = hit['_source']
                    # print("HIT:",hit['_score'],hit['_id'],hit.keys())
                    print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
                    print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
                    print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
                    print(f"   Link: {result.get('link', 'N/A')}")
                    print()

retrieve_docs("machine learning")