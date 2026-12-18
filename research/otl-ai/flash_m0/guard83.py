"""Post-fit inference safeguard for uncertain changes of verb form."""
import action83


def ambiguous(a,b):
    # Different inflections can express the same action. Regular past
    # candidates must be long enough for an informative stem.
    if a.endswith('ing')==b.endswith('ing'):
        return False
    ing,other = (a,b) if a.endswith('ing') else (b,a)
    if not other.endswith('ed') or len(other)<5:
        return True
    if other.endswith('ied') and ing.endswith('ying'):
        return True
    return action83.stem(ing)==action83.stem(other)


def margin(encoder,state,premise,query):
    y = encoder.tag(query)
    for clause in premise[:-1].split('. '):
        x = encoder.tag(clause+'.')
        if x[:2]==y[:2] and ambiguous(x[2],y[2]):
            return None
    return action83.predict(encoder,state,premise,query)
