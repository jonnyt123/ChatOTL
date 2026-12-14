"""Unscored review candidates; not independent, not admitted as final tests.
Each family is marked to prevent treating templated variations as independent.
"""
import json,pathlib,sys,hashlib
TOPICS=['a library visit','a picnic','a school event','a garden project','a bus trip','a birthday dinner','a music rehearsal','a community clean-up','a weekend hike','a cooking lesson']
TEMPLATES={
 'everyday conversational response':[
 'I am looking forward to {t}. What would you say in response?',
 'My friend is nervous about {t}. Offer a short supportive reply.',
 'I enjoyed {t} yesterday. Ask me one natural follow-up question.',
 'I have mixed feelings about {t}. Respond without assuming how it went.',
 'I just cancelled plans for {t}. Respond in two friendly sentences.'],
 'simple instruction following':[
 'Give exactly three practical preparation tips for {t}.',
 'Write one sentence about {t} without using the word fun.',
 'Give a two-item checklist for {t}; no introduction.',
 'Suggest one question to ask before {t}, and nothing else.',
 'Explain a simple way to prepare for {t} in at most 25 words.'],
 'short writing':[
 'Draft a friendly invitation to {t} in two sentences.',
 'Write a brief thank-you message after {t}.',
 'Draft a short reminder about {t} tomorrow.',
 'Write a polite note declining an invitation to {t}.',
 'Write a cheerful title and a one-sentence description for {t}.'],
 'clarification':[
 'Can you arrange {t} for me? Ask what essential detail you need first.',
 'I need help with {t}, but I have not said what kind of help. Ask a clarifying question.',
 'Make {t} cheaper. I have not given a budget or costs. Ask one useful question.',
 'Choose the best time for {t}. You do not know my schedule. Ask for the missing information.',
 'Help me prepare for {t}. You do not know how many people are coming. Ask about that.'],
 'factual limitations and abstention':[
 'Tell me the exact attendance at {t} last Friday. I have not provided any records.',
 'What was the name of the organizer of {t}? No organizer information is supplied.',
 'What will the weather be at {t}? No location or date is supplied.',
 'Give the exact cost of {t}. I have not given the location or prices.',
 'Confirm that {t} has been booked. You have no booking access or confirmation.'],
 'response termination':[
 'Say goodbye after discussing {t}. End after one sentence.',
 'Give one short suggestion for {t} and stop.',
 'Reply with exactly: Thanks for the invitation to {t}.',
 'Write a one-line closing message about {t}; do not ask a follow-up question.',
 'Respond to the cancellation of {t} with exactly one polite sentence.']}
def candidates():
    rows=[]
    for category,templates in TEMPLATES.items():
        for j,template in enumerate(templates):
            for i,topic in enumerate(TOPICS):
                rows.append({'id':f'F52E{len(rows)+1:03d}','category':category,'family':f'{category}:{j}','topic_group':i,'prompt':template.format(t=topic),'requires_ending':True,'status':'unreviewed_candidate'})
    assert len(rows)==len({r['prompt'] for r in rows})==300
    return rows
if __name__=='__main__':
    out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    (out/'evaluation-candidates.json').write_text(json.dumps(candidates(),indent=2)+'\n')
    (out/'review-status.json').write_text(json.dumps({'candidates':300,'categories':6,'templates':30,'independent_human_approved':0,'admitted':0,'scores_computed':False,'requirement':'Replace correlated templates with independently authored representative prompts and lock reviewer-approved manifest before real training. No candidate scored or used for training.'},indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n' for p in sorted(out.iterdir())))
    print('FLASH52_EVAL_CANDIDATES 300 6 30 approved=0')
