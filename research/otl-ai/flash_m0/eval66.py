"""F66 held-out families, fixed before learning; independently enumerated from the
training grammar. Authored research fixtures, not human-reviewed dialogue."""
# Each row is a complete four-operation contrast in copy/reverse/first/last order.
LEXICAL=(
 ('echo the roster without permutation','echo the roster in converse succession','pluck the foremost member','pluck the hindmost member'),
 ('relay the lineup as constituted','relay the lineup in retrograde succession','isolate the element at the outset','isolate the element at the conclusion'),
 ('recite the chain in its native succession','recite the chain in inverse succession','yield the inaugural element','yield the concluding element'),
 ('retain the ordering of the ensemble','invert the ordering of the ensemble','select the antecedent-most member','select the subsequent-most member'),
 ('reproduce the progression as furnished','reproduce the progression in reverse traversal','extract the leading constituent','extract the trailing constituent'),
 ('transmit the string in unchanged succession','transmit the string in contrary succession','return the lowest-indexed constituent','return the highest-indexed constituent'),
 ('keep the arrangement in its given progression','keep the arrangement in reversed progression','return the element at the origin','return the element at the terminus'),
 ('enumerate the series as received','enumerate the series in retrograde order','take the opening constituent','take the closing constituent'),
)
VALIDATION=(
 ('restate the series without reordering','restate the series in backward sequence','give the member at the initial point','give the member at the final point'),
 ('preserve the given sequence of members','turn the given sequence of members around','choose the member at the starting point','choose the member at the ending point'),
 ('repeat the complete arrangement unchanged','repeat the complete arrangement reversed','provide the earliest constituent','provide the latest constituent'),
 ('copy every constituent in supplied order','copy every constituent in opposite order','retrieve the leftmost constituent','retrieve the rightmost constituent'),
)
# Distinct instruction wrappers, including natural request forms.
TEST_WRAPS=('my request is: {}','for this input, {}','the desired operation is: {}','please make sure to {}')
VAL_WRAPS=('kindly carry out: {}','please perform: {}')
TRAIN_WRAPS=('{}','please {}','could you {}','for these values {}','now {}','I want you to {}')
