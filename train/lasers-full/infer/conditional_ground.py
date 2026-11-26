def conditional_ground(pipe,images,queries,sets,batch_size=4):
 result=[[] for _ in sets];items=[]
 for i,(image,query,targets) in enumerate(zip(images,queries,sets)):
  for target in targets:
   text='Original query: '+query+'\nTarget category: '+target['category'];items.append((i,image,text,target))
 for offset in range(0,len(items),batch_size):
  batch=items[offset:offset+batch_size];pred,_=pipe.ground([x[1] for x in batch],[x[2] for x in batch])
  for (i,image,text,target),predictions in zip(batch,pred):
   boxes=predictions[0]['boxes'] if predictions else target['boxes'];result[i].append({**target,'boxes':boxes})
 return result
