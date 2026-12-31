function plane_matlab(folder,n,cases)
% File rows run along the first MATLAB dimension. All stencils are symmetric.
assert(maxNumCompThreads == 1)
disp(version)
disp(ver('images'))
for name = split(string(cases),',')'
    one(fullfile(folder,name),n,name)
end
end

function one(folder,n,name)
kind = 'single';
if startsWith(name,"u16")
    kind = 'uint16';
elseif startsWith(name,"labels") || name == "disk"
    kind = 'uint8';
end
f=fopen(fullfile(folder,'input'),'rb','ieee-le');
a=fread(f,[n n],['*' kind]);
assert(fclose(f)==0 && numel(a)==n*n)
% imfilter requires double weights. The nine dyadic weights are exact.
k=ones(3)/32; k(2,2)=6/32;
se=strel('diamond',1);
cut=single(0.125);
if endsWith(name,"ramp"), cut=single(127); end
if startsWith(name,"u16"), cut=uint16(127); end
r=7;
if startsWith(name,"u16") || name=="disk" || name=="conv", r=10; end
if name=="fft", r=4; end
f=fopen(fullfile(folder,'times'),'w');
for i=1:r
    clear out back
    if name=="fft"
        t=tic; out=fft2(a); dt=toc(t);
        t=tic; back=ifft2(out,'symmetric'); inv=toc(t);
        assert(isa(out,'single') && isa(back,'single') && isreal(back))
        dump(fullfile(folder,"back"+i),back);
        fprintf(f,'%.0f %.0f\n',1e9*dt,1e9*inv);
        continue
    elseif name=="disk"
        t=tic; out=imdilate(a,se); dt=toc(t);
    elseif name=="conv"
        t=tic; out=imfilter(a,k,0,'conv','same'); dt=toc(t);
        assert(isa(out,'single'))
    elseif startsWith(name,"median")
        t=tic; out=medfilt2(a,[5 5],'zeros'); dt=toc(t);
    elseif startsWith(name,"labels")
        t=tic; out=bwlabel(a,4); dt=toc(t);
    else
        t=tic; out=a>cut; dt=toc(t);
    end
    fprintf(f,'%.0f\n',1e9*dt);
end
assert(fclose(f)==0);
if name=="fft"
    out=[real(out(:)) imag(out(:))].';
elseif islogical(out)
    out=uint8(out);
end
dump(fullfile(folder,'output'),out)
end

function dump(path,a)
f=fopen(path,'wb','ieee-le');
assert(fwrite(f,a,class(a))==numel(a) && fclose(f)==0)
end
