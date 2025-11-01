from pyparsing import Word, alphas, infixNotation, opAssoc, ParserElement, oneOf, Group, QuotedString

ParserElement.enablePackrat()

class BoolOperand:
    def __init__(self, t):
        self.term = t[0]
    def to_es(self):
        return {
            "multi_match": {
                "query": self.term,
                "fields": ["title", "body", "abstract", "author"]
            }
        }

class BoolOp:
    def __init__(self, t):
        self.args = [a if hasattr(a, "to_es") else BoolOperand([a]) for a in t[0][0::2]]
    def _to_es_bool(self, clause):
        return {clause: [a.to_es() for a in self.args]}
    def to_es(self):
        return {}

class AndOp(BoolOp):
    def to_es(self):
        # return self._to_es_bool("must")
        return {"bool": self._to_es_bool("must")}

class OrOp(BoolOp):
    def to_es(self):
        query = self._to_es_bool("should")
        query["minimum_should_match"] = 1
        # return query
        return {"bool": query}

class NotOp(BoolOp):
    def to_es(self):
        # return self._to_es_bool("must_not")
        return {"bool": self._to_es_bool("must_not")}

def parse_boolean_query(query_str):
    term = Word(alphas) | QuotedString('"')
    AND = oneOf("AND and")
    OR = oneOf("OR or")
    NOT = oneOf("NOT not")

    expr = infixNotation(term,
        [
            (NOT, 1, opAssoc.RIGHT, NotOp),
            (AND, 2, opAssoc.LEFT, AndOp),
            (OR, 2, opAssoc.LEFT, OrOp),
        ]
    )

    parsed = expr.parseString(query_str, parseAll=True)[0]
    bool_query = parsed.to_es()
    return {"bool": bool_query}

print(parse_boolean_query('Automatic AND (Termination OR Analysis)'))














# from pyparsing import Word, alphas, infixNotation, opAssoc, ParserElement, oneOf, Group, QuotedString

# ParserElement.enablePackrat()

# class BoolOperand:
#     def __init__(self, t):
#         self.term = t[0]
#     def to_es(self):
#         return {
#             "multi_match": {
#                 "query": self.term,
#                 "fields": ["title", "body", "abstract", "author"]
#             }
#         }

# class BoolOp:
#     def __init__(self, t):
#         self.args = [a if hasattr(a, "to_es") else BoolOperand([a]) for a in t[0][0::2]]
#     def _to_es_bool(self, clause):
#         return {clause: [a.to_es() for a in self.args]}
#     def to_es(self):
#         return {}

# class AndOp(BoolOp):
#     def to_es(self):
#         # return self._to_es_bool("must")
#         return {"bool": self._to_es_bool("must")}

# class OrOp(BoolOp):
#     def to_es(self):
#         query = self._to_es_bool("should")
#         query["minimum_should_match"] = 1
#         # return query
#         return {"bool": query}

# class NotOp(BoolOp):
#     def to_es(self):
#         # return self._to_es_bool("must_not")
#         return {"bool": self._to_es_bool("must_not")}

# def parse_boolean_query_2(query_str):
#     term = Word(alphas) | QuotedString('"')
#     AND = oneOf("AND and")
#     OR = oneOf("OR or")
#     NOT = oneOf("NOT not")

#     expr = infixNotation(term,
#         [
#             (NOT, 1, opAssoc.RIGHT, NotOp),
#             (AND, 2, opAssoc.LEFT, AndOp),
#             (OR, 2, opAssoc.LEFT, OrOp),
#         ]
#     )

#     parsed = expr.parseString(query_str, parseAll=True)[0]
#     bool_query = parsed.to_es()
#     return {"bool": bool_query}

# # Test example
# # print(parse_boolean_query_2('Automatic AND (Termination OR Analysis)'))
