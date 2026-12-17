from django.http import JsonResponse
from django.shortcuts import render

from .doc_search_model import get_search_service, get_suggestions


def _parse_bool(val: str, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _format_hit(hit: dict) -> dict:
    src = hit.get("_source", {})
    pdf_link = src.get("link", "N/A")
    page_link = pdf_link.replace("pdf", "abs") if isinstance(pdf_link, str) else "N/A"
    highlight_list = hit.get("highlight", {}).get("abstract") or hit.get("highlight", {}).get("body")
    if highlight_list:
        snippet = highlight_list[0].replace("-\n", "")
    else:
        abstract = (src.get("abstract") or "").replace("-\n", "").strip()
        snippet = (abstract[:450] + "...") if len(abstract) > 450 else abstract

    return {
        "id": src.get("id", "N/A"),
        "title": src.get("title", "N/A"),
        "author": src.get("author", "N/A"),
        "abstract": src.get("abstract", ""),
        "highlight": snippet,
        "pdf_link": pdf_link,
        "page_link": page_link,
        "category": src.get("category", ""),
        "score": round(float(hit.get("_score", 0.0)), 4),
        "rerank_score": round(float(hit["rerank_score"]), 4) if "rerank_score" in hit else None,
        "source_ranks": hit.get("source_ranks", {}),
    }


def _to_legacy_tuple(item: dict) -> tuple:
    return (
        item["id"],
        item["title"],
        item["author"],
        item["highlight"],
        item["pdf_link"],
        item["page_link"],
    )


def home(request):
    return render(request, "new_simple_search.html")


def simple_search(request):
    return render(request, "new_simple_search.html")


def field_search(request):
    return render(request, "new_field_search.html")


def boolean_search(request):
    return render(request, "new_boolean_search.html")


def simple_search_results(request):
    return render(request, "simple_search_results.html")


def field_search_results(request):
    return render(request, "field_search_results.html")


def boolean_search_results(request):
    return render(request, "boolean_search_results.html")


def fetch_simple_search(request):
    model = request.GET.get("model", "hybrid") or "hybrid"
    expansion = request.GET.get("expansion", "none") or "none"
    query = request.GET.get("query", "").strip()
    change = _parse_bool(request.GET.get("change", "True"), default=True)
    rerank = _parse_bool(request.GET.get("rerank", "False"), default=False)
    diversity = _parse_bool(request.GET.get("diversity", "False"), default=False)
    ask_rag = _parse_bool(request.GET.get("ask", "False"), default=False)

    service = get_search_service()
    resp = service.search(
        query=query,
        method="simple",
        model=model,
        expansion=expansion,
        num_results=10,
        change=change,
        rerank=rerank,
        diversity=diversity,
        ask_rag=ask_rag,
    )

    formatted = [_format_hit(hit) for hit in resp["results"]]
    context = {
        "results": [_to_legacy_tuple(item) for item in formatted],
        "rich_results": formatted,
        "change": resp["change"],
        "corrected_query": resp["corrected_query"],
        "query": query,
        "model": model,
        "expansion": expansion,
        "rerank": rerank,
        "diversity": diversity,
        "ask": ask_rag,
        "timings": resp["timings_ms"],
        "rag": resp["rag"],
    }
    return render(request, "simple_search_results.html", context)


def fetch_boolean_search(request):
    model = request.GET.get("model", "bm25") or "bm25"
    expansion = request.GET.get("expansion", "none") or "none"
    query = request.GET.get("query", "").strip()
    change = _parse_bool(request.GET.get("change", "True"), default=True)

    service = get_search_service()
    resp = service.search(
        query=query,
        method="boolean",
        model=model,
        expansion=expansion,
        num_results=10,
        change=change,
        diversity=True,
    )

    formatted = [_format_hit(hit) for hit in resp["results"]]
    context = {
        "results": [_to_legacy_tuple(item) for item in formatted],
        "change": resp["change"],
        "corrected_query": resp["corrected_query"],
        "query": query,
        "model": model,
        "expansion": expansion,
        "timings": resp["timings_ms"],
    }
    return render(request, "boolean_search_results.html", context)


def fetch_field_search(request):
    model = request.GET.get("model", "bm25") or "bm25"
    expansion = request.GET.get("expansion", "none") or "none"
    title = request.GET.get("title", "").strip()
    author = request.GET.get("author", "").strip()
    body = request.GET.get("body", "").strip()
    change = _parse_bool(request.GET.get("change", "True"), default=True)
    query = [title, author, body]

    service = get_search_service()
    resp = service.search(
        query=query,
        method="field",
        model=model,
        expansion=expansion,
        num_results=10,
        change=change,
        diversity=True,
    )

    formatted = [_format_hit(hit) for hit in resp["results"]]
    context = {
        "results": [_to_legacy_tuple(item) for item in formatted],
        "change": resp["change"],
        "corrected_query": resp["corrected_query"],
        "query": query,
        "model": model,
        "expansion": expansion,
        "timings": resp["timings_ms"],
    }
    return render(request, "field_search_results.html", context)


def suggest(request):
    q = request.GET.get("q", "")
    suggestions = get_suggestions(q)
    return JsonResponse({"suggestions": suggestions})


def api_search(request):
    """JSON search endpoint returning ranked papers, stage latencies, and optional RAG synthesis."""
    query = (request.GET.get("q") or request.GET.get("query") or "").strip()
    if not query:
        return JsonResponse({"error": "Missing required query parameter 'q'."}, status=400)

    method = request.GET.get("method", "simple")
    model = request.GET.get("model", "hybrid")
    expansion = request.GET.get("expansion", "none")
    change = _parse_bool(request.GET.get("change", "False"), default=False)
    rerank = _parse_bool(request.GET.get("rerank", "True"), default=True)
    diversity = _parse_bool(request.GET.get("diversity", "False"), default=False)
    ask_rag = _parse_bool(request.GET.get("ask", "False"), default=False)
    try:
        k = max(1, min(50, int(request.GET.get("k", "10"))))
    except ValueError:
        k = 10

    try:
        service = get_search_service()
        resp = service.search(
            query=query,
            method=method,
            model=model,
            expansion=expansion,
            num_results=k,
            change=change,
            rerank=rerank,
            diversity=diversity,
            ask_rag=ask_rag,
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        return JsonResponse({"error": f"Search failed: {exc}"}, status=500)

    formatted = [_format_hit(hit) for hit in resp["results"]]
    return JsonResponse(
        {
            "query": query,
            "corrected_query": resp["corrected_query"],
            "spell_corrected": resp["change"],
            "method": method,
            "model": model,
            "expansion": expansion,
            "rerank": rerank,
            "diversity": diversity,
            "timings_ms": resp["timings_ms"],
            "rag": resp["rag"],
            "count": len(formatted),
            "results": formatted,
        }
    )


def api_health(request):
    """Health & index readiness endpoint."""
    try:
        service = get_search_service()
        es = service.es_model.es
        connected = bool(es.ping())
        indices = {}
        for idx in ("docsbm25", "docstfidf"):
            if es.indices.exists(index=idx):
                indices[idx] = es.count(index=idx)["count"]
            else:
                indices[idx] = 0
        return JsonResponse(
            {
                "status": "ok" if connected else "degraded",
                "elasticsearch_connected": connected,
                "device": service.es_model.device,
                "embedding_model": service.es_model.embedding_model_name,
                "indices": indices,
            }
        )
    except Exception as exc:
        return JsonResponse({"status": "error", "detail": str(exc)}, status=503)
