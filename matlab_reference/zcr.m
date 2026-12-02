function z = zcr(x)
x = x(:);
signs = sign(x);
signs(signs==0) = 1;
changes = signs(1:end-1) .* signs(2:end);
z = sum(changes < 0) / (length(x)-1);
end