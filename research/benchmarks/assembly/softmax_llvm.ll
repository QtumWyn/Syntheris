; Function Signature: fused_softmax_cross_entropy!(Array{Float32, 2}, Array{Float32, 2}, Array{Int32, 1})
define double @"julia_fused_softmax_cross_entropy!_7372"(ptr noundef nonnull align 8 dereferenceable(32) %"gradient_buffer::Array", ptr noundef nonnull align 8 dereferenceable(32) %"logits::Array", ptr noundef nonnull align 8 dereferenceable(24) %"targets::Array") #0 {
top:
  %gcframe1 = alloca [3 x ptr], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %gcframe1, i8 0, i64 24, i1 true)
  %thread_ptr = call ptr asm "movq %fs:0, $0", "=r"() #18
  %tls_ppgcstack = getelementptr inbounds i8, ptr %thread_ptr, i64 -8
  %tls_pgcstack = load ptr, ptr %tls_ppgcstack, align 8
  store i64 4, ptr %gcframe1, align 8
  %frame.prev = getelementptr inbounds ptr, ptr %gcframe1, i64 1
  %task.gcstack = load ptr, ptr %tls_pgcstack, align 8
  store ptr %task.gcstack, ptr %frame.prev, align 8
  store ptr %gcframe1, ptr %tls_pgcstack, align 8
  %"logits::Array.size_ptr" = getelementptr inbounds i8, ptr %"logits::Array", i64 16
  %"logits::Array.size.sroa.0.0.copyload" = load i64, ptr %"logits::Array.size_ptr", align 8
  %"logits::Array.size.sroa.7.0.logits::Array.size_ptr.sroa_idx" = getelementptr inbounds i8, ptr %"logits::Array", i64 24
  %"logits::Array.size.sroa.7.0.copyload" = load i64, ptr %"logits::Array.size.sroa.7.0.logits::Array.size_ptr.sroa_idx", align 8
  %0 = icmp slt i64 %"logits::Array.size.sroa.0.0.copyload", 1
  br i1 %0, label %L930, label %L6

L6:                                               ; preds = %top
  %1 = icmp slt i64 %"logits::Array.size.sroa.7.0.copyload", 1
  br i1 %1, label %L927, label %L9

L9:                                               ; preds = %L6
  %"gradient_buffer::Array.size_ptr" = getelementptr inbounds i8, ptr %"gradient_buffer::Array", i64 16
  %"gradient_buffer::Array.size.sroa.0.0.copyload" = load i64, ptr %"gradient_buffer::Array.size_ptr", align 8
  %.not = icmp eq i64 %"gradient_buffer::Array.size.sroa.0.0.copyload", %"logits::Array.size.sroa.0.0.copyload"
  %"gradient_buffer::Array.size.sroa.2.0.gradient_buffer::Array.size_ptr.sroa_idx" = getelementptr inbounds i8, ptr %"gradient_buffer::Array", i64 24
  %"gradient_buffer::Array.size.sroa.2.0.copyload" = load i64, ptr %"gradient_buffer::Array.size.sroa.2.0.gradient_buffer::Array.size_ptr.sroa_idx", align 8
  %.not396 = icmp eq i64 %"gradient_buffer::Array.size.sroa.2.0.copyload", %"logits::Array.size.sroa.7.0.copyload"
  %or.cond = select i1 %.not, i1 %.not396, i1 false
  br i1 %or.cond, label %L28, label %L924

L28:                                              ; preds = %L9
  %"targets::Array.size_ptr" = getelementptr inbounds i8, ptr %"targets::Array", i64 16
  %"targets::Array.size.0.copyload" = load i64, ptr %"targets::Array.size_ptr", align 8
  %.not397 = icmp eq i64 %"targets::Array.size.0.copyload", %"logits::Array.size.sroa.7.0.copyload"
  br i1 %.not397, label %L68, label %L921

L68:                                              ; preds = %L28
  %memoryref_data = load ptr, ptr %"targets::Array", align 8
  %2 = load i32, ptr %memoryref_data, align 4
  %3 = icmp slt i32 %2, 0
  %4 = sext i32 %2 to i64
  %5 = icmp sle i64 %"logits::Array.size.sroa.0.0.copyload", %4
  %narrow.not425 = or i1 %3, %5
  br i1 %narrow.not425, label %L918, label %L81.lr.ph

L81.lr.ph:                                        ; preds = %L68
  %invariant.gep = getelementptr i8, ptr %memoryref_data, i64 -4
  %6 = add nuw i64 %"logits::Array.size.sroa.7.0.copyload", 1
  br label %L81

L81:                                              ; preds = %L110, %L81.lr.ph
  %value_phi13426 = phi i64 [ 2, %L81.lr.ph ], [ %8, %L110 ]
  %exitcond433.not = icmp eq i64 %value_phi13426, %6
  br i1 %exitcond433.not, label %L122, label %L110

L110:                                             ; preds = %L81
  %memoryref_offset = shl i64 %value_phi13426, 2
  %gep = getelementptr i8, ptr %invariant.gep, i64 %memoryref_offset
  %7 = load i32, ptr %gep, align 4
  %8 = add i64 %value_phi13426, 1
  %9 = icmp slt i32 %7, 0
  %10 = sext i32 %7 to i64
  %11 = icmp sle i64 %"logits::Array.size.sroa.0.0.copyload", %10
  %narrow.not = or i1 %9, %11
  br i1 %narrow.not, label %L918, label %L81

L122:                                             ; preds = %L81
  %12 = mul i64 %"logits::Array.size.sroa.7.0.copyload", %"logits::Array.size.sroa.0.0.copyload"
  %.not402 = icmp eq i64 %12, 0
  br i1 %.not402, label %L271.preheader.split, label %L155

L155:                                             ; preds = %L122
  %13 = getelementptr inbounds { ptr, ptr }, ptr %"gradient_buffer::Array", i64 0, i32 1
  %14 = load ptr, ptr %13, align 8
  %"gradient_buffer::Array.ref.mem.ptr_ptr" = getelementptr inbounds i8, ptr %14, i64 8
  %bitcast38 = load ptr, ptr %"gradient_buffer::Array.ref.mem.ptr_ptr", align 8
  %15 = getelementptr inbounds { ptr, ptr }, ptr %"logits::Array", i64 0, i32 1
  %16 = load ptr, ptr %15, align 8
  %"logits::Array.ref.mem.ptr_ptr" = getelementptr inbounds i8, ptr %16, i64 8
  %bitcast39 = load ptr, ptr %"logits::Array.ref.mem.ptr_ptr", align 8
  %.not404.not = icmp eq ptr %bitcast38, %bitcast39
  br i1 %.not404.not, label %L157, label %L199

L157:                                             ; preds = %L155
  %17 = call [1 x ptr] @j_ArgumentError_7375(ptr nonnull @"jl_global#7376.jit")
  %gc_slot_addr_0 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %18 = extractvalue [1 x ptr] %17, 0
  store ptr %18, ptr %gc_slot_addr_0, align 8
  %ptls_field = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load = load ptr, ptr %ptls_field, align 8
  %"box::ArgumentError" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load, i32 360, i32 16, i64 133558502852816) #12
  %"box::ArgumentError.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError", i64 -1
  store atomic i64 133558502852816, ptr %"box::ArgumentError.tag_addr" unordered, align 8
  store ptr %18, ptr %"box::ArgumentError", align 8
  store ptr null, ptr %gc_slot_addr_0, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError")
  unreachable

L199:                                             ; preds = %L155
  %memoryref_data47 = load ptr, ptr %"logits::Array", align 8
  %19 = load float, ptr %memoryref_data47, align 4
  %20 = fsub float %19, %19
  %21 = fcmp uno float %20, 0.000000e+00
  br i1 %21, label %L915, label %L207.lr.ph

L207.lr.ph:                                       ; preds = %L199
  %invariant.gep429 = getelementptr i8, ptr %memoryref_data47, i64 -4
  %22 = add i64 %12, 1
  br label %L207

L207:                                             ; preds = %L242, %L207.lr.ph
  %value_phi58427 = phi i64 [ 2, %L207.lr.ph ], [ %24, %L242 ]
  %exitcond435.not = icmp eq i64 %value_phi58427, %22
  br i1 %exitcond435.not, label %L271.preheader.split, label %L242

L242:                                             ; preds = %L207
  %memoryref_offset66 = shl i64 %value_phi58427, 2
  %gep430 = getelementptr i8, ptr %invariant.gep429, i64 %memoryref_offset66
  %23 = load float, ptr %gep430, align 4
  %24 = add i64 %value_phi58427, 1
  %25 = fsub float %23, %23
  %26 = fcmp uno float %25, 0.000000e+00
  br i1 %26, label %L915, label %L207

L271.preheader.split:                             ; preds = %L207, %L122
  %value_phi104 = call i64 @llvm.smax.i64(i64 %"logits::Array.size.sroa.0.0.copyload", i64 1)
  %27 = icmp eq i64 %"logits::Array.size.sroa.0.0.copyload", 1
  %28 = add nsw i64 %value_phi104, -1
  br label %L271

L271:                                             ; preds = %L823, %L271.preheader.split
  %"logits::Array.size117.sroa.0.0.copyload" = phi i64 [ %"logits::Array.size201.sroa.0.0.copyload", %L823 ], [ %"logits::Array.size.sroa.0.0.copyload", %L271.preheader.split ]
  %value_phi82 = phi i64 [ %88, %L823 ], [ 1, %L271.preheader.split ]
  %value_phi84 = phi double [ %69, %L823 ], [ 0.000000e+00, %L271.preheader.split ]
  %29 = add nuw i64 %value_phi82, 4611686018427387903
  %memoryref_data94 = load ptr, ptr %"logits::Array", align 8
  %30 = shl i64 %29, 2
  %memoryref_byteoffset97 = mul i64 %30, %"logits::Array.size117.sroa.0.0.copyload"
  %memoryref_data102 = getelementptr inbounds i8, ptr %memoryref_data94, i64 %memoryref_byteoffset97
  %31 = load float, ptr %memoryref_data102, align 4
  br i1 %27, label %L440, label %L350.preheader

L350.preheader:                                   ; preds = %L271
  %32 = mul i64 %"logits::Array.size117.sroa.0.0.copyload", %29
  %invariant.gep431 = getelementptr i8, ptr %memoryref_data94, i64 -4
  %min.iters.check453 = icmp slt i64 %"logits::Array.size.sroa.0.0.copyload", 33
  br i1 %min.iters.check453, label %scalar.ph452, label %vector.ph454

vector.ph454:                                     ; preds = %L350.preheader
  %n.vec456 = and i64 %28, -32
  %ind.end = or disjoint i64 %n.vec456, 2
  %minmax.ident.splatinsert = insertelement <8 x float> poison, float %31, i64 0
  %minmax.ident.splat = shufflevector <8 x float> %minmax.ident.splatinsert, <8 x float> poison, <8 x i32> zeroinitializer
  br label %vector.body459

vector.body459:                                   ; preds = %vector.body459, %vector.ph454
  %index460 = phi i64 [ 0, %vector.ph454 ], [ %index.next468, %vector.body459 ]
  %vec.phi = phi <8 x float> [ %minmax.ident.splat, %vector.ph454 ], [ %39, %vector.body459 ]
  %vec.phi461 = phi <8 x float> [ %minmax.ident.splat, %vector.ph454 ], [ %40, %vector.body459 ]
  %vec.phi462 = phi <8 x float> [ %minmax.ident.splat, %vector.ph454 ], [ %41, %vector.body459 ]
  %vec.phi463 = phi <8 x float> [ %minmax.ident.splat, %vector.ph454 ], [ %42, %vector.body459 ]
  %offset.idx = or disjoint i64 %index460, 2
  %33 = add i64 %32, %offset.idx
  %34 = shl i64 %33, 2
  %35 = getelementptr i8, ptr %invariant.gep431, i64 %34
  %36 = getelementptr float, ptr %35, i64 8
  %37 = getelementptr float, ptr %35, i64 16
  %38 = getelementptr float, ptr %35, i64 24
  %wide.load464 = load <8 x float>, ptr %35, align 4
  %wide.load465 = load <8 x float>, ptr %36, align 4
  %wide.load466 = load <8 x float>, ptr %37, align 4
  %wide.load467 = load <8 x float>, ptr %38, align 4
  %39 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load464, <8 x float> %vec.phi)
  %40 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load465, <8 x float> %vec.phi461)
  %41 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load466, <8 x float> %vec.phi462)
  %42 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load467, <8 x float> %vec.phi463)
  %index.next468 = add nuw i64 %index460, 32
  %43 = icmp eq i64 %index.next468, %n.vec456
  br i1 %43, label %middle.block451, label %vector.body459

middle.block451:                                  ; preds = %vector.body459
  %rdx.minmax = call <8 x float> @llvm.maximum.v8f32(<8 x float> %39, <8 x float> %40)
  %rdx.minmax469 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %rdx.minmax, <8 x float> %41)
  %rdx.minmax470 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %rdx.minmax469, <8 x float> %42)
  %44 = call float @llvm.vector.reduce.fmaximum.v8f32(<8 x float> %rdx.minmax470)
  %cmp.n458 = icmp eq i64 %28, %n.vec456
  br i1 %cmp.n458, label %L440, label %scalar.ph452

scalar.ph452:                                     ; preds = %middle.block451, %L350.preheader
  %bc.resume.val457 = phi i64 [ %ind.end, %middle.block451 ], [ 2, %L350.preheader ]
  %bc.merge.rdx = phi float [ %44, %middle.block451 ], [ %31, %L350.preheader ]
  br label %L350

L350:                                             ; preds = %L350, %scalar.ph452
  %value_phi108 = phi i64 [ %48, %L350 ], [ %bc.resume.val457, %scalar.ph452 ]
  %value_phi110 = phi float [ %47, %L350 ], [ %bc.merge.rdx, %scalar.ph452 ]
  %45 = add i64 %32, %value_phi108
  %memoryref_offset123 = shl i64 %45, 2
  %gep432 = getelementptr i8, ptr %invariant.gep431, i64 %memoryref_offset123
  %46 = load float, ptr %gep432, align 4
  %47 = call float @llvm.maximum.f32(float %46, float %value_phi110)
  %.not407.not = icmp eq i64 %value_phi108, %value_phi104
  %48 = add nuw i64 %value_phi108, 1
  br i1 %.not407.not, label %L440, label %L350

L440:                                             ; preds = %L350, %middle.block451, %L271
  %value_phi133 = phi float [ %31, %L271 ], [ %44, %middle.block451 ], [ %47, %L350 ]
  %memoryref_data138 = load ptr, ptr %"targets::Array", align 8
  %memoryref_offset140 = shl i64 %value_phi82, 2
  %49 = getelementptr i8, ptr %memoryref_data138, i64 %memoryref_offset140
  %memoryref_data146 = getelementptr i8, ptr %49, i64 -4
  %50 = load i32, ptr %memoryref_data146, align 4
  %51 = sext i32 %50 to i64
  br label %L462

L462:                                             ; preds = %L462, %L440
  %value_phi152 = phi i64 [ %62, %L462 ], [ 1, %L440 ]
  %value_phi154 = phi float [ %61, %L462 ], [ 0.000000e+00, %L440 ]
  %"logits::Array.size161.sroa.0.0.copyload" = load i64, ptr %"logits::Array.size_ptr", align 8
  %52 = mul i64 %"logits::Array.size161.sroa.0.0.copyload", %29
  %53 = add i64 %52, %value_phi152
  %memoryref_data165 = load ptr, ptr %"logits::Array", align 8
  %memoryref_offset167 = shl i64 %53, 2
  %54 = getelementptr i8, ptr %memoryref_data165, i64 %memoryref_offset167
  %memoryref_data173 = getelementptr i8, ptr %54, i64 -4
  %55 = load float, ptr %memoryref_data173, align 4
  %56 = fsub float %55, %value_phi133
  %57 = call float @j_exp_7378(float %56)
  %memoryref_data182 = load ptr, ptr %"gradient_buffer::Array", align 8
  %"gradient_buffer::Array.size181.sroa.0.0.copyload" = load i64, ptr %"gradient_buffer::Array.size_ptr", align 8
  %58 = mul i64 %"gradient_buffer::Array.size181.sroa.0.0.copyload", %29
  %59 = add i64 %58, %value_phi152
  %memoryref_offset184 = shl i64 %59, 2
  %60 = getelementptr i8, ptr %memoryref_data182, i64 %memoryref_offset184
  %memoryref_data190 = getelementptr i8, ptr %60, i64 -4
  store float %57, ptr %memoryref_data190, align 4
  %61 = fadd float %value_phi154, %57
  %.not408.not = icmp eq i64 %value_phi152, %"logits::Array.size.sroa.0.0.copyload"
  %62 = add nuw i64 %value_phi152, 1
  br i1 %.not408.not, label %L663.preheader, label %L462

L663.preheader:                                   ; preds = %L462
  %63 = call float @j_log_7379(float %61)
  %"logits::Array.size201.sroa.0.0.copyload" = load i64, ptr %"logits::Array.size_ptr", align 8
  %64 = mul i64 %"logits::Array.size201.sroa.0.0.copyload", %29
  %memoryref_data205 = load ptr, ptr %"logits::Array", align 8
  %memoryref_offset207 = add i64 %64, %51
  %memoryref_byteoffset208 = shl i64 %memoryref_offset207, 2
  %memoryref_data213 = getelementptr inbounds i8, ptr %memoryref_data205, i64 %memoryref_byteoffset208
  %65 = load float, ptr %memoryref_data213, align 4
  %66 = fsub float %65, %value_phi133
  %67 = fsub float %63, %66
  %68 = fpext float %67 to double
  %69 = fadd double %value_phi84, %68
  %70 = fdiv float 1.000000e+00, %61
  %"gradient_buffer::Array.size224.sroa.0.0.copyload" = load i64, ptr %"gradient_buffer::Array.size_ptr", align 8
  %71 = mul i64 %"gradient_buffer::Array.size224.sroa.0.0.copyload", %29
  %memoryref_data228 = load ptr, ptr %"gradient_buffer::Array", align 8
  %min.iters.check = icmp ult i64 %"logits::Array.size.sroa.0.0.copyload", 32
  br i1 %min.iters.check, label %scalar.ph, label %vector.ph

vector.ph:                                        ; preds = %L663.preheader
  %n.vec = and i64 %"logits::Array.size.sroa.0.0.copyload", 9223372036854775776
  %broadcast.splatinsert = insertelement <8 x float> poison, float %70, i64 0
  %broadcast.splat = shufflevector <8 x float> %broadcast.splatinsert, <8 x float> poison, <8 x i32> zeroinitializer
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %72 = add i64 %71, %index
  %73 = shl i64 %72, 2
  %74 = getelementptr inbounds i8, ptr %memoryref_data228, i64 %73
  %75 = getelementptr inbounds float, ptr %74, i64 8
  %76 = getelementptr inbounds float, ptr %74, i64 16
  %77 = getelementptr inbounds float, ptr %74, i64 24
  %wide.load = load <8 x float>, ptr %74, align 4
  %wide.load448 = load <8 x float>, ptr %75, align 4
  %wide.load449 = load <8 x float>, ptr %76, align 4
  %wide.load450 = load <8 x float>, ptr %77, align 4
  %78 = fmul <8 x float> %broadcast.splat, %wide.load
  %79 = fmul <8 x float> %broadcast.splat, %wide.load448
  %80 = fmul <8 x float> %broadcast.splat, %wide.load449
  %81 = fmul <8 x float> %broadcast.splat, %wide.load450
  store <8 x float> %78, ptr %74, align 4
  store <8 x float> %79, ptr %75, align 4
  store <8 x float> %80, ptr %76, align 4
  store <8 x float> %81, ptr %77, align 4
  %index.next = add nuw i64 %index, 32
  %82 = icmp eq i64 %index.next, %n.vec
  br i1 %82, label %middle.block, label %vector.body

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %"logits::Array.size.sroa.0.0.copyload", %n.vec
  br i1 %cmp.n, label %L823, label %scalar.ph

scalar.ph:                                        ; preds = %middle.block, %L663.preheader
  %bc.resume.val = phi i64 [ %n.vec, %middle.block ], [ 0, %L663.preheader ]
  br label %L666

L666:                                             ; preds = %L666, %scalar.ph
  %value_phi216428 = phi i64 [ %bc.resume.val, %scalar.ph ], [ %85, %L666 ]
  %memoryref_offset230 = add i64 %71, %value_phi216428
  %memoryref_byteoffset231 = shl i64 %memoryref_offset230, 2
  %memoryref_data236 = getelementptr inbounds i8, ptr %memoryref_data228, i64 %memoryref_byteoffset231
  %83 = load float, ptr %memoryref_data236, align 4
  %84 = fmul float %70, %83
  store float %84, ptr %memoryref_data236, align 4
  %85 = add nuw nsw i64 %value_phi216428, 1
  %exitcond436.not = icmp eq i64 %85, %"logits::Array.size.sroa.0.0.copyload"
  br i1 %exitcond436.not, label %L823, label %L666

L823:                                             ; preds = %L666, %middle.block
  %memoryref_offset271 = add i64 %71, %51
  %memoryref_byteoffset272 = shl i64 %memoryref_offset271, 2
  %memoryref_data277 = getelementptr inbounds i8, ptr %memoryref_data228, i64 %memoryref_byteoffset272
  %86 = load float, ptr %memoryref_data277, align 4
  %87 = fadd float %86, -1.000000e+00
  store float %87, ptr %memoryref_data277, align 4
  %.not411.not = icmp eq i64 %value_phi82, %"logits::Array.size.sroa.7.0.copyload"
  %88 = add nuw i64 %value_phi82, 1
  br i1 %.not411.not, label %L910, label %L271

L910:                                             ; preds = %L823
  %89 = sitofp i64 %"logits::Array.size.sroa.7.0.copyload" to double
  %90 = fdiv double %69, %89
  %frame.prev522 = load ptr, ptr %frame.prev, align 8
  store ptr %frame.prev522, ptr %tls_pgcstack, align 8
  ret double %90

L915:                                             ; preds = %L242, %L199
  %91 = call [1 x ptr] @j_ArgumentError_7375(ptr nonnull @"jl_global#7385.jit")
  %gc_slot_addr_0478 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %92 = extractvalue [1 x ptr] %91, 0
  store ptr %92, ptr %gc_slot_addr_0478, align 8
  %ptls_field499 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load500 = load ptr, ptr %ptls_field499, align 8
  %"box::ArgumentError322" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load500, i32 360, i32 16, i64 133558502852816) #12
  %"box::ArgumentError322.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError322", i64 -1
  store atomic i64 133558502852816, ptr %"box::ArgumentError322.tag_addr" unordered, align 8
  store ptr %92, ptr %"box::ArgumentError322", align 8
  store ptr null, ptr %gc_slot_addr_0478, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError322")
  unreachable

L918:                                             ; preds = %L110, %L68
  %93 = call [1 x ptr] @j_ArgumentError_7375(ptr nonnull @"jl_global#7386.jit")
  %gc_slot_addr_0480 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %94 = extractvalue [1 x ptr] %93, 0
  store ptr %94, ptr %gc_slot_addr_0480, align 8
  %ptls_field503 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load504 = load ptr, ptr %ptls_field503, align 8
  %"box::ArgumentError332" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load504, i32 360, i32 16, i64 133558502852816) #12
  %"box::ArgumentError332.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError332", i64 -1
  store atomic i64 133558502852816, ptr %"box::ArgumentError332.tag_addr" unordered, align 8
  store ptr %94, ptr %"box::ArgumentError332", align 8
  store ptr null, ptr %gc_slot_addr_0480, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError332")
  unreachable

L921:                                             ; preds = %L28
  %95 = call [1 x ptr] @j_DimensionMismatch_7387(ptr nonnull @"jl_global#7388.jit")
  %gc_slot_addr_0482 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %96 = extractvalue [1 x ptr] %95, 0
  store ptr %96, ptr %gc_slot_addr_0482, align 8
  %ptls_field507 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load508 = load ptr, ptr %ptls_field507, align 8
  %"box::DimensionMismatch" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load508, i32 360, i32 16, i64 133558418678928) #12
  %"box::DimensionMismatch.tag_addr" = getelementptr inbounds i64, ptr %"box::DimensionMismatch", i64 -1
  store atomic i64 133558418678928, ptr %"box::DimensionMismatch.tag_addr" unordered, align 8
  store ptr %96, ptr %"box::DimensionMismatch", align 8
  store ptr null, ptr %gc_slot_addr_0482, align 8
  call void @ijl_throw(ptr nonnull %"box::DimensionMismatch")
  unreachable

L924:                                             ; preds = %L9
  %97 = call [1 x ptr] @j_DimensionMismatch_7387(ptr nonnull @"jl_global#7390.jit")
  %gc_slot_addr_0484 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %98 = extractvalue [1 x ptr] %97, 0
  store ptr %98, ptr %gc_slot_addr_0484, align 8
  %ptls_field511 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load512 = load ptr, ptr %ptls_field511, align 8
  %"box::DimensionMismatch345" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load512, i32 360, i32 16, i64 133558418678928) #12
  %"box::DimensionMismatch345.tag_addr" = getelementptr inbounds i64, ptr %"box::DimensionMismatch345", i64 -1
  store atomic i64 133558418678928, ptr %"box::DimensionMismatch345.tag_addr" unordered, align 8
  store ptr %98, ptr %"box::DimensionMismatch345", align 8
  store ptr null, ptr %gc_slot_addr_0484, align 8
  call void @ijl_throw(ptr nonnull %"box::DimensionMismatch345")
  unreachable

L927:                                             ; preds = %L6
  %99 = call [1 x ptr] @j_ArgumentError_7375(ptr nonnull @"jl_global#7391.jit")
  %gc_slot_addr_0486 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %100 = extractvalue [1 x ptr] %99, 0
  store ptr %100, ptr %gc_slot_addr_0486, align 8
  %ptls_field515 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load516 = load ptr, ptr %ptls_field515, align 8
  %"box::ArgumentError353" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load516, i32 360, i32 16, i64 133558502852816) #12
  %"box::ArgumentError353.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError353", i64 -1
  store atomic i64 133558502852816, ptr %"box::ArgumentError353.tag_addr" unordered, align 8
  store ptr %100, ptr %"box::ArgumentError353", align 8
  store ptr null, ptr %gc_slot_addr_0486, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError353")
  unreachable

L930:                                             ; preds = %top
  %101 = call [1 x ptr] @j_ArgumentError_7375(ptr nonnull @"jl_global#7392.jit")
  %gc_slot_addr_0488 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %102 = extractvalue [1 x ptr] %101, 0
  store ptr %102, ptr %gc_slot_addr_0488, align 8
  %ptls_field519 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load520 = load ptr, ptr %ptls_field519, align 8
  %"box::ArgumentError359" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load520, i32 360, i32 16, i64 133558502852816) #12
  %"box::ArgumentError359.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError359", i64 -1
  store atomic i64 133558502852816, ptr %"box::ArgumentError359.tag_addr" unordered, align 8
  store ptr %102, ptr %"box::ArgumentError359", align 8
  store ptr null, ptr %gc_slot_addr_0488, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError359")
  unreachable
}
