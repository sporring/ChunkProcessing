function cp_matlab(op, n, input, output, height, width, side, kernelPath)
% Raw little-endian samples are X-fastest, hence MATLAB dimensions X,Y,Z.
if any(strcmp(op, {'convolve','copy','convolve-io'}))
    if nargin == 8
        n = [width height n];
        taps = read_volume(kernelPath,[side side side]);
        k = reshape(taps(end:-1:1),size(taps)); % convn reverses all axes
    else
        n = [n n n];
        k = ones(3,3,3,'single') / 32;
        k(2,2,2) = 6/32;
    end
    io = ~strcmp(op, 'convolve');
    if ~io
        a = read_volume(input,n);
    end
    for i = 1:10
        t = tic;
        if io
            a = read_volume(input,n);
        end
        if strcmp(op,'copy')
            result = a;
        else
            result = convn(a,k,'same');
        end
        if io
            write_volume(output,result);
        end
        elapsed = toc(t);
        fprintf('ms %.9f\n', elapsed*1000);
        if io
            clear a
        end
        if i < 10
            clear result
        end
    end
    if ~io
        write_volume(output,result);
    end
    return
end
if strcmp(op, 'threshold')
    kind = '*uint16';
else
    kind = '*uint8';
end
f = fopen(input, 'rb', 'ieee-le');
a = reshape(fread(f, n^3, kind), [n n n]);
fclose(f);
if ~strcmp(op, 'threshold')
    footprint = false(3,3,3);
    if strcmp(op, 'dilate')
        % imdilate reflects the offsets.
        footprint(1:2,2:3,1:2) = true;
    else
        footprint(2:3,1:2,2:3) = true;
    end
    element = strel(footprint);
end
for i = 1:10
    t = tic;
    switch op
        case 'threshold'
            result = uint8(a >= uint16(128));
        case 'dilate'
            result = imdilate(a, element);
        case 'erode'
            result = imerode(a, element);
            % MATLAB uses a neutral exterior. Our erosion reads zero.
            result(end,:,:) = 0;
            result(:,1,:) = 0;
            result(:,:,end) = 0;
    end
    elapsed = toc(t);
    fprintf('ms %.9f\n', elapsed*1000);
    if i < 10
        clear result
    end
end
f = fopen(output,'wb');
fwrite(f,result,'uint8');
fclose(f);
end

function a = read_volume(input,n)
f = fopen(input,'rb','ieee-le');
a = reshape(fread(f,inf,'*single'),n);
assert(fclose(f) == 0);
end

function write_volume(output,a)
f = fopen(output,'wb','ieee-le');
count = fwrite(f,a,'single');
assert(fclose(f) == 0 && count == numel(a));
end
