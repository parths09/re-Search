def tokenize(query):
    tokens = []
    token = ''
    i = 0
    while i < len(query):
        c = query[i]
        if c.isspace():
            if token:
                tokens.append(token)
                token = ''
            i += 1
            continue
        if c in '()':
            if token:
                tokens.append(token)
                token = ''
            tokens.append(c)
            i += 1
            continue
        # Check for operators AND, OR, NOT as whole words
        if query[i:i+3].upper() == 'AND':
            if token:
                tokens.append(token)
                token = ''
            tokens.append('AND')
            i += 3
            continue
        if query[i:i+2].upper() == 'OR':
            if token:
                tokens.append(token)
                token = ''
            tokens.append('OR')
            i += 2
            continue
        if query[i:i+3].upper() == 'NOT':
            if token:
                tokens.append(token)
                token = ''
            tokens.append('NOT')
            i += 3
            continue
        token += c
        i += 1
    if token:
        tokens.append(token)
    return tokens

def merge_nodes(op, left, right):    
    def combine_lists(key):
        vals = []
        if key in left:
            vals.extend(left[key])
        else:
            if 'term' in left:
                vals.append(left)
        if key in right:
            vals.extend(right[key])
        else:
            if 'term' in right:
                vals.append(right)
        return vals if vals else None

    merged = {}

    merged[op] = combine_lists(op)

    merged_must_not = []
    if 'must_not' in left:
        merged_must_not.extend(left['must_not'])
    if 'must_not' in right:
        merged_must_not.extend(right['must_not'])
    if merged_must_not:
        merged['must_not'] = merged_must_not

    if op == 'should':
        merged['minimum_should_match'] = 1

    return merged

# def parse_expression(tokens):
#     def parse_factor(tokens):
#         if not tokens:
#             raise ValueError("Unexpected end of input")
#         token = tokens.pop(0)
#         if token == '(':
#             node = parse_or(tokens)
#             if not tokens or tokens.pop(0) != ')':
#                 raise ValueError("Missing closing parenthesis")
#             return node
#         elif token.upper() == 'NOT':
#             operand = parse_factor(tokens)
#             return {'must_not': [operand]}
#         else:
#             # operand (term)
#             return {'term': token}

#     # def parse_and(tokens):
#     #     left = parse_factor(tokens)
#     #     while tokens and tokens[0].upper() == 'AND':
#     #         tokens.pop(0)
#     #         right = parse_and(tokens)
#     #         left = merge_nodes('should', left, right)
#     #     return left

#     # def parse_or(tokens):
#     #     left = parse_and(tokens)
#     #     while tokens and tokens[0].upper() == 'OR':
#     #         tokens.pop(0)
#     #         right = parse_and(tokens)
#     #         # Elasticsearch bool query 'should' combines OR
#     #         # left = {'should': [left, right], 'minimum_should_match': 1}
#     #         left = merge_nodes('should', left, right)
#     #     return left
#     def parse_and(tokens):
#         left = parse_factor(tokens)
#         while tokens and tokens[0].upper() == 'AND':
#             tokens.pop(0)
#             right = parse_factor(tokens)
#             left = merge_nodes('must', left, right)  # changed from 'should' to 'must'
#         return left

#     def parse_or(tokens):
#         left = parse_and(tokens)
#         while tokens and tokens[0].upper() == 'OR':
#             tokens.pop(0)
#             right = parse_and(tokens)
#             left = merge_nodes('should', left, right)
#         return left

#     return parse_or(tokens)
def parse_expression(tokens):
    return parse_or(tokens)

def parse_or(tokens):
    left, tokens = parse_and(tokens)
    while tokens and tokens[0].upper() == 'OR':
        tokens = tokens[1:]
        right, tokens = parse_and(tokens)
        left = merge_nodes('should', left, right)
    return left, tokens

def parse_and(tokens):
    left, tokens = parse_factor(tokens)
    while tokens and tokens[0].upper() == 'AND':
        tokens = tokens[1:]
        right, tokens = parse_factor(tokens)
        left = merge_nodes('must', left, right)
    return left, tokens

def parse_factor(tokens):
    if not tokens:
        raise ValueError("Unexpected end of input")
    token = tokens[0]
    tokens = tokens[1:]
    if token == '(':
        node, tokens = parse_or(tokens)
        if not tokens or tokens[0] != ')':
            raise ValueError("Missing closing parenthesis")
        tokens = tokens[1:]  # consume ')'
        return node, tokens
    elif token.upper() == 'NOT':
        operand, tokens = parse_factor(tokens)
        return {'must_not': [operand]}, tokens
    else:
        return {'term': token}, tokens

def to_elasticsearch_bool(parsed_node):
    # Transform the parsed structure into Elasticsearch bool query format recursively
    if 'term' in parsed_node:
        return {
            "multi_match": {
                "query": parsed_node['term'],
                "fields": ["title", "body", "abstract", "author"]
            }
        }
    if 'must' in parsed_node:
        return {
            "bool": {
                "must": [to_elasticsearch_bool(child) for child in parsed_node['must']]
            }
        }
    if 'should' in parsed_node:
        return {
            "bool": {
                "should": [to_elasticsearch_bool(child) for child in parsed_node['should']],
                "minimum_should_match": 1
            }
        }
    if 'must_not' in parsed_node:
        return {
            "bool": {
                "must_not": [to_elasticsearch_bool(child) for child in parsed_node['must_not']]
            }
        }
    raise ValueError("Invalid parse node")

def parse_boolean_query(query_str):
    tokens = tokenize(query_str)
    parsed = parse_expression(tokens)
    if tokens:
        raise ValueError("Unexpected tokens after parsing")
    return {"bool": to_elasticsearch_bool(parsed)['bool']}

# Example:
print(parse_boolean_query("Automatic AND Termination OR Analysis NOT (Test OR Example)"))
# print(tokenize("Automatic AND Termination OR Analysis NOT (Test OR Example)"))