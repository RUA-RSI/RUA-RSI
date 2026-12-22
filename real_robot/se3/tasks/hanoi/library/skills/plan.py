
def plan_stack_moves(robot, stacks, destination, small_to_large):
    """Compute a legal recovery sequence from visually confirmed bottom-to-top peg stacks. No motion. Returns moves or an error for missing/duplicated pieces or illegal order; does not infer off-board pieces or reachability."""
    pegs=list(stacks)
    if destination not in pegs:
        return {'ok':False,'reason':'destination absent from supplied pegs'}
    rank={name:i for i,name in enumerate(small_to_large)}
    if len(rank)!=len(small_to_large):
        return {'ok':False,'reason':'piece ranks must be unique'}
    seen=[]; initial=[None]*len(rank)
    for p,peg in enumerate(pegs):
        row=stacks[peg]
        if any(name not in rank for name in row):
            return {'ok':False,'reason':'unknown piece'}
        if any(rank[row[j]] <= rank[row[j+1]] for j in range(len(row)-1)):
            return {'ok':False,'reason':'larger-on-smaller order already present'}
        for name in row:
            seen.append(name);initial[rank[name]]=p
    if len(seen)!=len(rank) or len(set(seen))!=len(rank):
        return {'ok':False,'reason':'every piece must appear exactly once; first locate any missing piece'}
    start=tuple(initial);goal=tuple([pegs.index(destination)]*len(rank))
    queue=[start];parents={start:None};head=0
    while head<len(queue):
        state=queue[head];head+=1
        if state==goal:break
        tops={}
        for i,p in enumerate(state):
            if p not in tops:tops[p]=i
        for src,piece in tops.items():
            for dst in range(len(pegs)):
                if dst==src or (dst in tops and tops[dst]<piece):continue
                nxt=list(state);nxt[piece]=dst;nxt=tuple(nxt)
                if nxt not in parents:
                    parents[nxt]=(state,{'piece':small_to_large[piece],'from':pegs[src],'to':pegs[dst]})
                    queue.append(nxt)
    if goal not in parents:return {'ok':False,'reason':'no legal path among supplied pegs'}
    moves=[];state=goal
    while parents[state] is not None:
        state,action=parents[state];moves.append(action)
    moves.reverse()
    return {'ok':True,'moves':moves,'transfers':len(moves),'warning':'confirm each peg is reachable; execute observed motion phases separately'}
