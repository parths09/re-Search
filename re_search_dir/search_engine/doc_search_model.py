# Create your views here.
import json
from .es_model import docSearchModel
from .utils import get_docs_dict

es_model = docSearchModel()
docs_data = None
for index_name in ["docsbm25", "docstfidf"]:
    # if es_model.es.indices.exists(index=index_name):
    #     es_model.es.indices.delete(index=index_name)
    #     print(f"Deleted existing index: {index_name}")
    if not es_model.es.indices.exists(index=index_name):

        es_model.create_index(index_name)
        if docs_data is None:
            docs_data = get_docs_dict(max_docs=None) #load only once
        es_model.index_docs(index_name, docs_data)

    else:
        print(f"{index_name} INDEX already exists !!!")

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
    if(method=="field"): change = False
    if(change is True):
        corrected_query=es_model.suggest_correction(query,index_name)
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
        results = es_model.query_data_field_search(title, body, author, model.upper(), num_results)
    return [results,change,corrected_query]

def get_suggestions(q: str, n: int = 5) -> list:
    return es_model.suggest_queries(q,n)