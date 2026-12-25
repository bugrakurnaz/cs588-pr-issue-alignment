"""Decode the final complete assessment in a single saved Claude response.

The model can self-correct within its single answer. Keep the raw answer intact;
select the last complete assessment object for this packet, without new inference.
Never repair fields, choose by label, or pool separate model attempts.
"""
import json

def extract(text,packet_id):
    decoder=json.JSONDecoder()
    candidates=[]
    for offset,char in enumerate(text):
        if char!='{':continue
        try:value,end=decoder.raw_decode(text,offset)
        except json.JSONDecodeError:continue
        if isinstance(value,dict) and value.get('packet_id')==packet_id and all(k in value for k in ['assessable','label','missing','tangling','evidence','limitations']):
            candidates.append((value,offset,end))
    if not candidates:raise ValueError('No complete assessment JSON for the expected packet')
    value,start,end=candidates[-1]
    return value,{'policy':'last complete assessment JSON within the same single response','complete_assessment_objects':len(candidates),'selected_start':start,'selected_end':end,'raw_response_preserved':True}
