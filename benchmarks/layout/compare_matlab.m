function compare_matlab(run)
% Run with -singleCompThread from the directory containing the raw fixtures.
assert(maxNumCompThreads == 1)
fid = fopen(sprintf('matlab-%d.csv',run),'wt');
assert(fid>=0)
cleanup=onCleanup(@() fclose(fid));
for key = ["ramp","uniform"]
    src = readraw(key+".raw",'*single');
    med = readraw(key+".ref",'*single');
    mask = logical(readraw(key+".mask",'*uint8'));
    labels = readraw(key+".labels",'*int32');
    if key=="ramp"
        level=single(127);
    else
        level=single(0.125);
    end
    for op = ["median","threshold","labels"]
        for rep=0:6
            switch op
                case "median"
                    t=tic;
                    out=medfilt3(src,[5 5 5],'zeros');
                    dt=toc(t);
                    assert(isa(out,'single') && isequal(typecast(out(:),'uint32'),typecast(med(:),'uint32')))
                case "threshold"
                    t=tic;
                    out=src>level;
                    dt=toc(t);
                    assert(isequal(out,mask))
                case "labels"
                    t=tic;
                    out=bwlabeln(mask,6);
                    dt=toc(t);
                    assert(isa(out,'double') && isequal(out>0,mask))
                    % The first voxel of each ID defines the canonical numbering.
                    [ids,~,index]=unique(out(:),'stable');
                    assert(ids(1)==0 && numel(ids)==double(max(labels(:)))+1)
                    assert(isequal(int32(index-1),labels(:)))
            end
            fprintf(fid,'%s,%s,MATLAB,%d,%.0f\n',op,key,rep,1e9*dt);
            clear out
        end
    end
end
end

function a = readraw(filename,kind)
f=fopen(filename,'rb','ieee-le');
assert(f>=0)
a=reshape(fread(f,inf,kind),[128,128,32]);
fclose(f);
end
