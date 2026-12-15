"""F66 directional concept training data.
New authored research text, not scraped or human-reviewed conversations.
Each two-item family contrasts canonical beginning-to-end vs end-to-beginning
or beginning vs end. Concepts are auxiliary labels, never routed as requests."""
CONCEPTS=(
 ('the sequence proceeds in its original order','the sequence proceeds in its opposite order'),
 ('reading begins at the left edge','reading begins at the right edge'),
 ('traversal runs from head to tail','traversal runs from tail to head'),
 ('the walk follows increasing indices','the walk follows decreasing indices'),
 ('the progression goes from start to finish','the progression goes from finish to start'),
 ('the scan starts with the oldest record','the scan starts with the newest record'),
 ('the path follows the normal reading order','the path opposes the normal reading order'),
 ('the order runs from low indices to high','the order runs from high indices to low'),
 ('the chain is visited from its beginning','the chain is visited from its ending'),
 ('the list is read forwards','the list is read backwards'),
 ('visit the entries in the order received','visit the entries in the opposite order received'),
 ('the chosen position is the first in the list','the chosen position is the last in the list'),
 ('the location is at the head of the queue','the location is at the tail of the queue'),
 ('the selected item is at the front','the selected item is at the back'),
 ('the member is at the earliest list position','the member is at the latest list position'),
 ('the index is the minimum valid index','the index is the maximum valid index'),
 ('the token lies at the left boundary','the token lies at the right boundary'),
 ('the element occupies the opening slot','the element occupies the closing slot'),
 ('the position is where the sequence begins','the position is where the sequence ends'),
 ('the member comes before every other member','the member comes after every other member'),
 ('start on the side bearing the first element','start on the side bearing the last element'),
 ('the traversal preserves the arrangement','the traversal reverses the arrangement'),
 ('the sequence is followed as it was written','the sequence is followed against its written order'),
 ('the index moves upwards from zero','the index moves downwards from the maximum'),
 ('the visit proceeds towards later positions','the visit proceeds towards earlier positions'),
 ('the selected position precedes the others','the selected position follows the others'),
 ('the chain is traversed along its given order','the chain is traversed against its given order'),
 ('the endpoint chosen is the initial endpoint','the endpoint chosen is the final endpoint'),
 ('the element appears first when read normally','the element appears last when read normally'),
 ('the visit begins with the initial item','the visit begins with the terminal item'),
 ('the series is followed in ascending position','the series is followed in descending position'),
 ('the input is retained in its supplied order','the input is inverted from its supplied order'),
)
# Direct instruction families cover distinct verbs, syntax and domains, rather
# than just the same quantity/direction template.
DIRECT=(
 ('write the characters just as they appear','write the characters in the opposite order','write only the first character','write only the last character'),
 ('repeat the roster as printed','read the roster from bottom to top','name the person at the top of the roster','name the person at the bottom of the roster'),
 ('read the queue from front to back','read the queue from back to front','name the front member of the queue','name the back member of the queue'),
 ('keep the entered order of the symbols','reverse the entered order of the symbols','give the symbol at the start','give the symbol at the finish'),
 ('leave all the values in place','turn the order of all values around','keep only the value at the front','keep only the value at the back'),
 ('copy the complete row from left to right','copy the complete row from right to left','copy the value on the far left','copy the value on the far right'),
 ('read each item in its numbered position order','read each item in reverse numbered position order','choose the item with minimum index','choose the item with maximum index'),
 ('restate the letters in the sequence supplied','restate the letters with their sequence reversed','give the letter before all the rest','give the letter after all the rest'),
 ('return the input exactly as listed','return the input with the list order flipped','return the first listed value only','return the final listed value only'),
 ('write down the row without rearranging it','write down the row starting from the last item','write down just the opening item','write down just the ending item'),
 ('keep every member in its current position','invert the positions of all the members','extract only the starting member','extract only the ending member'),
 ('list the elements by increasing position','list the elements by decreasing position','give the element in position zero','give the element in the last position'),
 ('repeat every token in the given arrangement','repeat every token with the arrangement reversed','take just the token at the beginning','take just the token at the end'),
 ('show the entire chain in its existing order','show the entire chain in the opposite order','show the member at the head of the chain','show the member at the tail of the chain'),
 ('enumerate the items without changing the order','enumerate the items from last to first','select the first item in the enumeration','select the last item in the enumeration'),
 ('read out the values in normal reading order','read out the values in reverse reading order','read out only the leftmost value','read out only the rightmost value'),
 ('preserve the order of the supplied records','reverse the order of the supplied records','select the record at the first position','select the record at the last position'),
 ('repeat the sequence from the start to the end','repeat the sequence from the end to the start','return the sequence starting element only','return the sequence ending element only'),
 ('display the entire string without alteration','display the entire string in opposite order','display its initial character alone','display its terminal character alone'),
 ('return all members in their original sequence','return all members in a reversed sequence','return only the earliest member','return only the latest member'),
 ('go through all the entries from first to last','go through all the entries from last to first','give the entry at the first position','give the entry at the last position'),
 ('keep the order in which the items arrived','invert the order in which the items arrived','give the item that arrived first','give the item that arrived last'),
 ('read every entry along the row as written','read every entry along the row backwards','give the first entry along the row','give the last entry along the row'),
 ('reproduce all the data in its original order','reproduce all the data in reverse order','reproduce just the first data item','reproduce just the last data item'),
)
QUANTITY=(
 ('the whole row','the one value'),('all the letters','a single letter'),
 ('every record','one record'),('the full sequence','only one element'),
 ('the entire list','just one member'),('all supplied tokens','one supplied token'),
 ('each listed value','a lone value'),('every entry','exactly one entry'),
)
TRAVERSE=(
 ('in the order received','in the opposite order'),('from head to tail','from tail to head'),
 ('from beginning to ending','from ending to beginning'),('in increasing position order','in decreasing position order'),
 ('in normal reading order','in reverse reading order'),('starting with the first item','starting with the last item'),
 ('from left towards right','from right towards left'),('from lowest to highest index','from highest to lowest index'),
)
POSITION=(
 ('at the first position','at the last position'),('at the head','at the tail'),
 ('at the beginning','at the ending'),('at the minimum index','at the maximum index'),
 ('on the left','on the right'),('at the front','at the back'),
 ('at the opening edge','at the closing edge'),('with the lowest index','with the highest index'),
)
GRAMMAR=('read {} {}','write {} {}','copy {} {}','return {} {}','show {} {}','give {} {}')
