function output=getBlockData(data_mat)
    b=data_mat.';
    bmap0=isnan(b);
    b(:,all(bmap0,1))=[];
    bmap0=~isnan(b);
    dat=b(bmap0);
    b(~bmap0)=inf;
    b=sort(b);
    bmap1=~isinf(b);
    b(bmap1)=dat(:);
    bmap2=isinf(b);
    b(isinf(b))=nan;
    output=b.';
end