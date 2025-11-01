import re
from typing import List, Dict, Any, Union


class BooleanQueryParser:
    """
    Parse boolean queries and convert them to Elasticsearch query format.
    Supports AND, OR, NOT operators and parentheses.
    """
    def __init__(self):
        self.pos = 0
        self.query = ""
        self.fields = ["title", "body", "author"]
    
    def parse(self, query_string: str) -> Dict[str, Any]:
        """
        Main method to parse a boolean query string.
        
        Args:
            query_string: Boolean query like "Automatic AND (Termination OR Analysis)"
        
        Returns:
            Elasticsearch query dictionary
        """
        self.query = query_string
        self.pos = 0
        
        result = self._parse_expression()
        
        # If result is a simple dict without 'bool' wrapper, wrap it
        if "bool" not in result:
            result = {"bool": result}
            
        return result
    
    def _skip_whitespace(self):
        """Skip whitespace characters."""
        while self.pos < len(self.query) and self.query[self.pos].isspace():
            self.pos += 1
    
    def _peek(self) -> str:
        """Peek at the current character without consuming it."""
        self._skip_whitespace()
        if self.pos < len(self.query):
            return self.query[self.pos]
        return ""
    
    def _parse_term(self) -> Dict[str, Any]:
        """Parse a single term (word or quoted phrase)."""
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
        else:
            # Parse regular word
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
    
    def _parse_operator(self) -> str:
        """Parse an operator (AND, OR, NOT)."""
        self._skip_whitespace()
        start = self.pos
        
        while (self.pos < len(self.query) and 
               self.query[self.pos].isalpha()):
            self.pos += 1
        
        op = self.query[start:self.pos].upper()
        return op if op in ["AND", "OR", "NOT"] else ""
    
    def _parse_primary(self) -> Dict[str, Any]:
        """Parse a primary expression (term, NOT term, or parenthesized expression)."""
        self._skip_whitespace()
        
        # Check for NOT operator
        if self.pos < len(self.query):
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
        
        # Check for parentheses
        if self._peek() == '(':
            self.pos += 1
            result = self._parse_expression()
            self._skip_whitespace()
            if self._peek() == ')':
                self.pos += 1
            return result
        
        # Parse a term
        return self._parse_term()
    
    def _parse_expression(self) -> Dict[str, Any]:
        """Parse a full expression with AND/OR operators."""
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
        
        # If no operators, return the single term
        if not operators:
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
        """Handle expressions with mixed AND/OR operators."""
        # Process AND operations first (higher precedence)
        i = 0
        while i < len(operators):
            if operators[i] == "AND":
                # Combine terms[i] and terms[i+1] with AND
                combined = {
                    "bool": {
                        "must": [terms[i], terms[i+1]]
                    }
                }
                terms = terms[:i] + [combined] + terms[i+2:]
                operators = operators[:i] + operators[i+1:]
            else:
                i += 1
        
        # Now all remaining operators should be OR
        if len(terms) == 1:
            return terms[0]
        
        return {
            "bool": {
                "should": terms,
                "minimum_should_match": 1
            }
        }


def parse_boolean_query_final(query_string: str) -> Dict[str, Any]:
    """
    Parse a boolean query string and return Elasticsearch query format.
    
    Examples:
        "machine learning" -> simple multi_match query
        "Automatic AND Termination" -> bool query with must clause
        "Automatic OR Termination" -> bool query with should clause
        "Automatic AND (Termination OR Analysis)" -> nested bool query
        "NOT spam" -> bool query with must_not clause
    
    Args:
        query_string: Boolean query string
    
    Returns:
        Dictionary in Elasticsearch query format
    """
    parser = BooleanQueryParser()
    return parser.parse(query_string)


# Test examples
if __name__ == "__main__":
    test_queries = [
        "Automatic AND Termination",
        "Automatic OR Termination",
        "Automatic AND (Termination OR Analysis)",
        "NOT spam",
        "machine learning AND NOT spam",
        "(deep OR machine) AND learning",
        '"neural networks" AND (training OR optimization)'
    ]
    
    import json
    for query in test_queries:
        print(f"\nQuery: {query}")
        result = parse_boolean_query_final(query)
        print(json.dumps(result, indent=2))