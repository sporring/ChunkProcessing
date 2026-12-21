function matched(root)
% One independent MATLAB process. X is the contiguous dimension on disk.
log = fopen(fullfile(root, "matlab.csv"), "w");
cleanup = onCleanup(@() fclose(log));
fprintf(log,"case,bits,mode,k,trial,ns_per_voxel\n");
disp(version)
for bits = [8 16]
    dtype = "uint" + bits;
    for name = ["ramp" "noise" "smooth" "bone"]
        base = name + "-" + bits;
        shape = [129 80 12];
        if name == "bone"
            shape = [128 128 12];
        end
        f = fopen(fullfile(root, base + ".raw"),"r","ieee-le");
        v = reshape(fread(f,inf,"*" + dtype),shape);
        fclose(f);
        for mode = ["zeros" "symmetric"]
            for k = [3 5 7]
                for trial = 0:6
                    t = tic;
                    result = medfilt3(v,[k k k],mode);
                    elapsed = toc(t);
                    if trial == 0
                        first = result;
                        file = base + "-" + mode + "-" + k + ".expected";
                        f = fopen(fullfile(root,file),"w","ieee-le");
                        assert(fwrite(f,first,dtype) == numel(v));
                        fclose(f);
                    end
                    assert(isequal(result,first) && strcmp(class(result),dtype));
                    fprintf(log,"%s,%d,%s,%d,%d,%.5f\n",name,bits,mode,k,trial,1e9*elapsed/numel(v));
                    clear result
                end
            end
        end
    end
end
end
