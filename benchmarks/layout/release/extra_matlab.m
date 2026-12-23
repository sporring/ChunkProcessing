function extra_matlab(op,n,src,dst,rounds)
assert(maxNumCompThreads == 1)
isMedian=strcmp(op,'median');
if isMedian
    kind='single';
else
    kind='uint8';
end
f=fopen(src,'rb','ieee-le');
a=reshape(fread(f,inf,['*' kind]),[n n n]);
assert(fclose(f)==0);
if ~isMedian
    a=logical(a);
end
for i=1:rounds
    if isMedian
        t=tic;
        out=medfilt3(a,[5 5 5],'zeros');
    else
        t=tic;
        out=bwlabeln(a,6);
    end
    fprintf('ms %.9f\n',toc(t)*1000);
    if i<rounds
        clear out
    end
end
assert((isMedian && isa(out,'single')) || (~isMedian && isa(out,'double')))
f=fopen(dst,'wb','ieee-le');
assert(fwrite(f,out,class(out))==n^3);
assert(fclose(f)==0);
end
