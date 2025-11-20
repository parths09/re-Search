from django.shortcuts import render,redirect
from django.http import HttpResponse, JsonResponse
from .doc_search_model import get_documents, get_suggestions

def home(request):
    return render(request,"new_simple_search.html")

def simple_search(request):
    return render(request,"new_simple_search.html")

def field_search(request):
    return render(request,"new_field_search.html")

def boolean_search(request):
    return render(request,"new_boolean_search.html")

def simple_search_results(request):
    return render(request,"simple_search_results.html")

def field_search_results(request):
    return render(request,"field_search_results.html")

def boolean_search_results(request):
    return render(request,"boolean_search_results.html")

def fetch_simple_search(request):
    model = request.GET.get('model', '')
    expansion = request.GET.get('expansion', '')
    query = request.GET.get('query', '')
    change = request.GET.get('change','')
    change = False if change=="False" else True
    print(model,expansion,query,change,type(change))

    results,change,corrected_query = get_documents(query,"simple",model,expansion,change=change)
    render_results = []
    for i, hit in enumerate(results, 1):
        result = hit['_source']
        print(hit["_id"])
        # print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
        # print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
        # print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
        # print(f"   Link: {result.get('link', 'N/A')}")
        # print()
        pdf_link = result.get('link', 'N/A')
        page_link = pdf_link.replace('pdf','abs')
        render_results.append((result.get('id','N/A'),result.get('title', 'N/A'),result.get('author', 'N/A'),
                               hit.get('highlight', {}).get('abstract', [""])[0].replace("-\n",""),result.get('link', 'N/A'),
                               page_link,
                               ))
    context = {'results':render_results,
               'change':change,
               'corrected_query':corrected_query,
               'query':query,
               'model':model,
               'expansion':expansion}
    return render(request,"simple_search_results.html",context)


def fetch_boolean_search(request):
    model = request.GET.get('model', '')
    expansion = request.GET.get('expansion', '')
    query = request.GET.get('query', '')
    change = request.GET.get('change','')
    change = False if change=="False" else True
    print(model,expansion,query,change,type(change))

    results,change,corrected_query = get_documents(query,"boolean",model,expansion,change=change)
    render_results = []
    for i, hit in enumerate(results, 1):
        result = hit['_source']
        # print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
        # print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
        # print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
        # print(f"   Link: {result.get('link', 'N/A')}")
        # print()
        pdf_link = result.get('link', 'N/A')
        page_link = pdf_link.replace('pdf','abs')
        render_results.append((result.get('id','N/A'),result.get('title', 'N/A'),result.get('author', 'N/A'),
                               hit.get('highlight', {}).get('abstract', [""])[0].replace("-\n",""),result.get('link', 'N/A'),
                               page_link,
                               ))
    context = {'results':render_results,
               'change':change,
               'corrected_query':corrected_query,
               'query':query,
               'model':model,
               'expansion':expansion}
    return render(request,"boolean_search_results.html",context)

def fetch_field_search(request):
    model = request.GET.get('model', '')
    expansion = request.GET.get('expansion', '')
    title = request.GET.get('title', '')
    author = request.GET.get('author','')
    body = request.GET.get('body','')
    change = request.GET.get('change','')
    query = [title,author,body]
    change = False if change=="False" else True
    print(model,expansion,query,change,type(change))

    results,change,corrected_query = get_documents(query,"field",model,expansion,change=change)
    render_results = []
    for i, hit in enumerate(results, 1):
        result = hit['_source']
        # print(f"{i}. {result.get('id','N/A')} {result.get('title', 'N/A')} ({result.get('author', 'N/A')})")
        # print(f"   Abstract: {result.get('abstract', 'N/A')[:100]}")
        # print(f"   Highlight: {hit.get('highlight', {}).get('body', [""])[0]}")
        # print(f"   Link: {result.get('link', 'N/A')}")
        # print()
        pdf_link = result.get('link', 'N/A')
        page_link = pdf_link.replace('pdf','abs')
        render_results.append((result.get('id','N/A'),result.get('title', 'N/A'),result.get('author', 'N/A'),
                               hit.get('highlight', {}).get('abstract', [""])[0].replace("-\n",""),result.get('link', 'N/A'),
                               page_link,
                               ))
    context = {'results':render_results,
               'change':change,
               'corrected_query':corrected_query,
               'query':query,
               'model':model,
               'expansion':expansion}
    return render(request,"field_search_results.html",context)

def suggest(request):
    q = request.GET.get("q", "")
    suggestions = get_suggestions(q)  # your existing function
    return JsonResponse({"suggestions": suggestions})