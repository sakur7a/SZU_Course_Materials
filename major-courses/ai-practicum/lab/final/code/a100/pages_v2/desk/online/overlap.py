"""Shared page-level non-maximum suppression for near-identical regions."""
def keep(rows,threshold=0.80):
    selected=[]
    for row in sorted(rows,key=lambda r:-r['score']):
        x,y,r,b=row['box']
        if r<=x or b<=y:continue
        for accepted in selected:
            u,v,w,h=accepted['box']
            inter=max(0,min(r,w)-max(x,u))*max(0,min(b,h)-max(y,v))
            if inter>=threshold*((r-x)*(b-y)+(w-u)*(h-v)-inter):break
        else:selected.append(row)
    return selected

