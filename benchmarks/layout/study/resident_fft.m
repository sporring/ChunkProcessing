function resident_fft(n,folder)
% X is the contiguous first dimension. Keep the native full complex output.
assert(maxNumCompThreads == 1)
file = fopen(fullfile(folder,'input'),'rb','ieee-le');
a = reshape(fread(file,inf,'*single'),[n n n]);
assert(fclose(file) == 0)
for i = 0:3
    t = tic;
    spectrum = fftn(a);
    forward = toc(t);
    t = tic;
    restored = ifftn(spectrum,'symmetric');
    inverse = toc(t);
    assert(isa(spectrum,'single') && ~isreal(spectrum) && isequal(size(spectrum),size(a)))
    assert(isa(restored,'single') && isreal(restored) && isequal(size(restored),size(a)))
    difference = 0;
    energy = 0;
    for z = 1:n
        x = double(a(:,:,z));
        difference = difference + sum((double(restored(:,:,z))-x).^2,'all');
        energy = energy + sum(x.^2,'all');
    end
    fprintf('pair %d %.9f %.9f %.17g\n',i,1000*forward,1000*inverse,sqrt(difference/energy));
    clear restored
    if i < 3
        clear spectrum
    end
end
% Only serialize the final spectrum. Interleave one plane at a time after timing.
file = fopen(fullfile(folder,'output'),'wb','ieee-le');
for z = 1:n
    plane = reshape(spectrum(:,:,z),1,[]);
    assert(fwrite(file,[real(plane);imag(plane)],'single') == 2*n*n)
end
assert(fclose(file) == 0)
end
