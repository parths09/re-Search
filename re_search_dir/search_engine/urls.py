from django.urls import path
from . import views

urlpatterns = [
    path('', views.simple_search, name='simple_search'),
    path('simple_search_results/', views.simple_search_results, name='simple_search_results'),
    path('field_search/', views.field_search, name='field_search'),
    path('field_search_results/', views.field_search_results, name='field_search_results'),
    path('boolean_search/', views.boolean_search, name='boolean_search'),
    path('boolean_search_results/', views.boolean_search_results, name='boolean_search_results'),

    path('search/simple/', views.fetch_simple_search, name='fetch_simple_search'),
    path('search/boolean/', views.fetch_boolean_search, name='fetch_boolean_search'),
    path('search/field/', views.fetch_field_search, name='fetch_field_search'),

    path('suggest/', views.suggest, name='suggest'),
    path('api/search/', views.api_search, name='api_search'),
    path('api/rag/', views.api_rag, name='api_rag'),
    path('api/health/', views.api_health, name='api_health'),
]
