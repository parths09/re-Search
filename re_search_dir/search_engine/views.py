from django.shortcuts import render,redirect
from django.http import HttpResponse
def home(request):
    return render(request,"simple_search.html")

def simple_search(request):
    return render(request,"simple_search.html")

def field_search(request):
    return render(request,"field_search.html")

def boolean_search(request):
    return render(request,"boolean_search.html")

def simple_search_results(request):
    return render(request,"simple_search_results.html")

def field_search_results(request):
    return render(request,"field_search_results.html")

def boolean_search_results(request):
    return render(request,"boolean_search_results.html")