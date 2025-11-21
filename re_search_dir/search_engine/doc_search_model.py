# Create your views here.
import json
import pandas as pds
from turtle import pd
import numpy as np
from .es_model import docSearchModel
from .utils import get_docs_dict
import pandas as pd
# from .search_documents import mmr_rerank
es_model = docSearchModel()
docs_data = None
for index_name in ["docsbm25", "docstfidf"]:

    # if es_model.es.indices.exists(index=index_name):
    #     es_model.es.indices.delete(index=index_name)
    #     print(f"Deleted existing index: {index_name}")

    if not es_model.es.indices.exists(index=index_name):

        es_model.create_index(index_name)

        if docs_data is None:
            data = pds.read_csv("../arXiv-DataFrame.csv",index_col=0)
            data_cs = data[data["Primary Category"].apply(lambda x:x[:2])=="cs"]
            docs_data = get_docs_dict(directory="../preprocessed_docs", max_docs=None,df=data_cs) #load only once

        es_model.index_docs(index_name, docs_data)

    else:
        print(f"{index_name} INDEX already exists !!!")

doc_similarity_tfidf = pd.read_parquet("../doc_doc_tfidf.parquet")
doc_similarity_bm25 = pd.read_parquet("../doc_doc_bm25.parquet")
# doc_similarity_tfidf = pd.read_parquet("doc_doc_tfidf.parquet") # for debugging
# doc_similarity_bm25 = pd.read_parquet("doc_doc_bm25.parquet") # for debugging

def get_documents(query:str|list[str],method:str,model:str,expansion:str,num_results:int=10,change = True):

    # Check if arguments are appropriate
    if(method not in ['simple','field','boolean']):
        raise Exception(f"{method} is not a valid method!!!")
    if(model not in ["tf-idf","bm25"]):
        raise Exception(f"{model} is not a valid model!!!")
    if(expansion not in ["none","synonyms","embedding"]):
        raise Exception(f"{expansion} is not a valid expansion!!!")

    expansion_num = {"none":0,"synonyms":1,"embedding":2}

    index_name = 'docstfidf' if model=='tf-idf' else 'docsbm25'
    corrected_query = ""
    # if(method=="field"): change = False
    if(change is True):
        if method!="boolean" and method!="field":
            corrected_query=es_model.suggest_correction(query,index_name)
            if corrected_query!=query:
                print(f"Showing results for : '{corrected_query}'")
                query = corrected_query
            else:
                change = False
        elif method=="boolean":
            corrected_query=query_corr_bool(query,index_name)
            if corrected_query!=query:
                print(f"Showing results for : '{corrected_query}'")
                query = corrected_query
            else:
                change = False
        elif method=="field":
            corrected_query=query_corr_field(query,index_name)
            if corrected_query!=query:
                print(f"Showing results for : '{corrected_query}'")
                query = corrected_query
            else:
                change = False
    
    if(method=="simple"):
        if(model=="tf-idf"):
            results = es_model.query_data_tfidf(query, num_results,expansion=expansion_num[expansion])
        elif(model=="bm25"):
            results = es_model.query_data_bm25(query, num_results,expansion=expansion_num[expansion])
    elif(method=="boolean"):
        results = es_model.query_data_bool(query,model.upper(),num_results)
    elif(method=="field"):
        # query will be [title,author,body]
        title = query[0]
        author = query[1]
        body = query[2]
        results = es_model.query_data_field_search(title, body, author, model.upper(), num_results,expansion=expansion_num[expansion])
    print(f"MMR Started for {len(results)} results")
    results = mmr_rerank(results,es_model,lambda_param=0.8,index_name=index_name)
    print("MMR Completed")
    return [results,change,corrected_query]

def get_suggestions(q: str, n: int = 5) -> list:
    return es_model.suggest_queries(q,n)

def query_corr_field(query,idx_name):
    corrected_title=es_model.suggest_correction(query[0],index_name=idx_name)
    query[0]=corrected_title
    corrected_body=es_model.suggest_correction(query[2],index_name=idx_name)
    query[2]=corrected_body
    return query

def query_corr_bool(query,idx_name):
    mod_query=""
    for i in range(len(query)):
        if query[i]=='(':
            if i+1<len(query) and query[i+1]!=' ':
                mod_query+=query[i]+' '
        elif query[i]==')':
            if i-1>=0 and query[i-1]!=' ':
                mod_query+=' '+query[i]
        else:
            mod_query+=query[i]
    words=mod_query.split(" ")
    for idx in range(len(words)):
        w=words[idx]
        if w.upper()=="AND" or w.upper()=="OR" or w=="(" or w==")":
            continue
        else:
            corrected_word=es_model.suggest_correction(w,index_name=idx_name)
            words[idx]=corrected_word
    corr_query=""
    for cor_wrd in words:
        if cor_wrd=='(':
            corr_query+=cor_wrd
        elif cor_wrd==')':
            if len(corr_query)>0 and corr_query[-1]==' ':
                corr_query=corr_query[:-1]+')'
        else:
            corr_query+=cor_wrd+' '
    return corr_query
# print(query_corr("Automatic AND ( Termination OR Analysis )"))

def mmr_rerank(results, model:docSearchModel, lambda_param: float,index_name:str):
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

    # Select the most relevant result first
    first_idx = np.argmax(relevance_scores)
    selected_indices.append(first_idx)
    candidate_indices.remove(first_idx)
    doc_similarity = doc_similarity_tfidf if index_name=="docstfidf" else doc_similarity_bm25

    while len(selected_indices) < len(results):
        mmr_scores = []
        # print("RUN",len(selected_indices))
        for idx in candidate_indices:
            hit = results[idx]
            sim_to_query = relevance_scores[idx]
            # sim_to_all = es_model.more_like_this_query(index_name,hit['_id'],100) # previous approach
            # sim_to_selected = [sim_to_all.get(results[x]['_id'],0) for x in selected_indices]
            sim_to_selected = []
            for x in selected_indices:
                try: 
                    idx2 = results[x]["_id"]
                    if(idx2 not in doc_similarity.index):
                        sim_to_selected.append(0)
                    else:
                        sim_to_selected.append(doc_similarity.loc[hit["_id"],idx2])
                except Exception as e:
                    print("ERROR",idx,x,results[x]["_id"])
                    raise Exception(e)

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