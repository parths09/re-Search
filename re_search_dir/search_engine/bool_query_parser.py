import re
from typing import List, Dict, Any, Union


class BooleanQueryParser:
    def __init__(self):
        self.pos = 0
        self.query = ""
        self.fields = ["title", "body", "author"]

    def parse(self, query_string: str) -> Dict[str, Any]:
        self.query = query_string
        self.pos = 0
        result = self._parse_expression()        
        if "bool" not in result:
            result = {"bool": result}
        return result
    
    def _skip_whitespace(self):
        while self.pos < len(self.query) and self.query[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        self._skip_whitespace()
        if self.pos < len(self.query):
            return self.query[self.pos]
        return ""
    
    def _parse_term(self) -> Dict[str, Any]:#Parse a single term (word or quoted phrase).
        self._skip_whitespace()
        # Handle quoted phrases
        if self.pos < len(self.query) and self.query[self.pos] == '"':
            self.pos += 1
            start = self.pos
            while self.pos < len(self.query) and self.query[self.pos] != '"':
                self.pos += 1
            term = self.query[start:self.pos]
            if self.pos < len(self.query):
                self.pos += 1  # Skip closing quote
        else: # Parse regular word
            start = self.pos
            while (self.pos < len(self.query) and 
                   not self.query[self.pos].isspace() and 
                   self.query[self.pos] not in '()'):
                self.pos += 1
            term = self.query[start:self.pos]
        
        return {
            "multi_match": {
                "query": term,
                "fields": self.fields
            }
        }
    
    def _parse_operator(self) -> str:   #Parse an operator (AND, OR, NOT)
        self._skip_whitespace()
        start = self.pos
        while (self.pos < len(self.query) and 
               self.query[self.pos].isalpha()):
            self.pos += 1
        op = self.query[start:self.pos].upper()
        return op if op in ["AND", "OR", "NOT"] else ""
    
    def _parse_primary(self) -> Dict[str, Any]:  #Parse a primary expression (term, NOT term, or parenthesized expression)
        self._skip_whitespace()
        if self.pos < len(self.query):      # Check for NOT operator
            saved_pos = self.pos
            op = self._parse_operator()
            if op == "NOT":
                inner = self._parse_primary()
                return {
                    "bool": {
                        "must_not": [inner]
                    }
                }
            else:
                self.pos = saved_pos
        if self._peek() == '(':     # Check for parentheses
            self.pos += 1
            result = self._parse_expression()
            self._skip_whitespace()
            if self._peek() == ')':
                self.pos += 1
            return result
        return self._parse_term()   # Parse a term
    
    def _parse_expression(self) -> Dict[str, Any]:  #Parse an expression with possible multiple terms and operators
        left = self._parse_primary()
        terms = [left]
        operators = []
        while True:
            self._skip_whitespace()
            if self.pos >= len(self.query) or self._peek() == ')':
                break
            saved_pos = self.pos
            op = self._parse_operator()
            if op not in ["AND", "OR"]:
                self.pos = saved_pos
                break
            operators.append(op)
            right = self._parse_primary()
            terms.append(right)
        # print("terms: ",terms)
        # print("ops",operators)
        if not operators:   # If no operators, return the single term
            return terms[0]
        # Determine the dominant operator
        # If all operators are the same, use that operator
        # If mixed, default to OR with minimum_should_match
        if all(op == "AND" for op in operators):
            return {
                "bool": {
                    "must": terms
                }
            }
        elif all(op == "OR" for op in operators):
            return {
                "bool": {
                    "should": terms,
                    "minimum_should_match": 1
                }
            }
        else:
            # Mixed operators - need to handle precedence
            # AND has higher precedence than OR
            return self._handle_mixed_operators(terms, operators)
    
    def _handle_mixed_operators(self, terms: List[Dict], operators: List[str]) -> Dict[str, Any]:
        # Handle expressions with mixed AND/OR operators
        # Process AND operations first (higher precedence)
        # print("ops",operators)
        i = 0
        while i < len(operators):
            if operators[i] == "AND":   # Combine terms[i] and terms[i+1] with AND
                combined = {
                    "bool": {
                        "must": [terms[i], terms[i+1]]
                    }
                }
                terms = terms[:i] + [combined] + terms[i+2:]
                operators = operators[:i] + operators[i+1:]
            else:
                i += 1
        if len(terms) == 1: # Now all remaining operators should be OR
            return terms[0]
        return {
            "bool": {
                "should": terms,
                "minimum_should_match": 1
            }
        }
    
def parse_boolean_query_final(query_string: str) -> Dict[str, Any]:
    parser = BooleanQueryParser()
    return parser.parse(query_string)
if __name__ == "__main__":
    test_queries = [
        # "Automatic AND Termination",
        # "Automatic OR Termination",
        # "Automatic AND (Termination OR Analysis)",
        # "NOT spam",
        # "machine learning AND NOT spam",
        # "(deep OR machine) AND learning",
        # '"neural networks" AND (training OR optimization)'
        'Automatic AND Termination OR Analysis'
    ]
    import json
    for query in test_queries:
        print(f"\nQuery: {query}")
        result = parse_boolean_query_final(query)
        # print(result)
        print(json.dumps(result, indent=2))