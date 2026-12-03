; Function Signature: fused_softmax_cross_entropy!(Array{Float32, 2}, Array{Float32, 2}, Array{Int32, 1})
define double @"julia_fused_softmax_cross_entropy!_4743"(ptr noundef nonnull align 8 dereferenceable(32) %"gradient_buffer::Array", ptr noundef nonnull align 8 dereferenceable(32) %"logits::Array", ptr noundef nonnull align 8 dereferenceable(24) %"targets::Array") #0 {
top:
  %gcframe1 = alloca [3 x ptr], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %gcframe1, i8 0, i64 24, i1 true)
  %thread_ptr = call ptr asm "movq %fs:0, $0", "=r"() #17
  %tls_ppgcstack = getelementptr inbounds i8, ptr %thread_ptr, i64 -8
  %tls_pgcstack = load ptr, ptr %tls_ppgcstack, align 8
  store i64 4, ptr %gcframe1, align 8
  %frame.prev = getelementptr inbounds ptr, ptr %gcframe1, i64 1
  %task.gcstack = load ptr, ptr %tls_pgcstack, align 8
  store ptr %task.gcstack, ptr %frame.prev, align 8
  store ptr %gcframe1, ptr %tls_pgcstack, align 8
  %"logits::Array.size_ptr" = getelementptr inbounds i8, ptr %"logits::Array", i64 16
  %"logits::Array.size.sroa.0.0.copyload" = load i64, ptr %"logits::Array.size_ptr", align 8
  %"logits::Array.size.sroa.8.0.logits::Array.size_ptr.sroa_idx" = getelementptr inbounds i8, ptr %"logits::Array", i64 24
  %"logits::Array.size.sroa.8.0.copyload" = load i64, ptr %"logits::Array.size.sroa.8.0.logits::Array.size_ptr.sroa_idx", align 8
  %0 = icmp slt i64 %"logits::Array.size.sroa.0.0.copyload", 1
  br i1 %0, label %L1128, label %L6

L6:                                               ; preds = %top
  %1 = icmp slt i64 %"logits::Array.size.sroa.8.0.copyload", 1
  br i1 %1, label %L1125, label %L9

L9:                                               ; preds = %L6
  %"gradient_buffer::Array.size_ptr" = getelementptr inbounds i8, ptr %"gradient_buffer::Array", i64 16
  %"gradient_buffer::Array.size.sroa.0.0.copyload" = load i64, ptr %"gradient_buffer::Array.size_ptr", align 8
  %.not = icmp eq i64 %"gradient_buffer::Array.size.sroa.0.0.copyload", %"logits::Array.size.sroa.0.0.copyload"
  %"gradient_buffer::Array.size.sroa.2.0.gradient_buffer::Array.size_ptr.sroa_idx" = getelementptr inbounds i8, ptr %"gradient_buffer::Array", i64 24
  %"gradient_buffer::Array.size.sroa.2.0.copyload" = load i64, ptr %"gradient_buffer::Array.size.sroa.2.0.gradient_buffer::Array.size_ptr.sroa_idx", align 8
  %.not414 = icmp eq i64 %"gradient_buffer::Array.size.sroa.2.0.copyload", %"logits::Array.size.sroa.8.0.copyload"
  %or.cond = select i1 %.not, i1 %.not414, i1 false
  br i1 %or.cond, label %L28, label %L1122

L28:                                              ; preds = %L9
  %"targets::Array.size_ptr" = getelementptr inbounds i8, ptr %"targets::Array", i64 16
  %"targets::Array.size.0.copyload" = load i64, ptr %"targets::Array.size_ptr", align 8
  %.not415 = icmp eq i64 %"targets::Array.size.0.copyload", %"logits::Array.size.sroa.8.0.copyload"
  br i1 %.not415, label %L68, label %L1119

L68:                                              ; preds = %L28
  %memoryref_data = load ptr, ptr %"targets::Array", align 8
  %2 = load i32, ptr %memoryref_data, align 4
  %3 = icmp slt i32 %2, 0
  %4 = sext i32 %2 to i64
  %5 = icmp sle i64 %"logits::Array.size.sroa.0.0.copyload", %4
  %narrow.not456 = or i1 %3, %5
  br i1 %narrow.not456, label %L1116, label %L81.lr.ph

L81.lr.ph:                                        ; preds = %L68
  %invariant.gep = getelementptr i8, ptr %memoryref_data, i64 -4
  %6 = add nuw i64 %"logits::Array.size.sroa.8.0.copyload", 1
  br label %L81

L81:                                              ; preds = %L110, %L81.lr.ph
  %value_phi13457 = phi i64 [ 2, %L81.lr.ph ], [ %8, %L110 ]
  %exitcond493.not = icmp eq i64 %value_phi13457, %6
  br i1 %exitcond493.not, label %L122, label %L110

L110:                                             ; preds = %L81
  %memoryref_offset = shl i64 %value_phi13457, 2
  %gep = getelementptr i8, ptr %invariant.gep, i64 %memoryref_offset
  %7 = load i32, ptr %gep, align 4
  %8 = add i64 %value_phi13457, 1
  %9 = icmp slt i32 %7, 0
  %10 = sext i32 %7 to i64
  %11 = icmp sle i64 %"logits::Array.size.sroa.0.0.copyload", %10
  %narrow.not = or i1 %9, %11
  br i1 %narrow.not, label %L1116, label %L81

L122:                                             ; preds = %L81
  %12 = mul i64 %"logits::Array.size.sroa.8.0.copyload", %"logits::Array.size.sroa.0.0.copyload"
  %.not420 = icmp eq i64 %12, 0
  br i1 %.not420, label %L122.L240.preheader.split_crit_edge, label %L155

L122.L240.preheader.split_crit_edge:              ; preds = %L122
  %memoryref_data80.pre = load ptr, ptr %"logits::Array", align 8
  br label %L240.preheader.split

L155:                                             ; preds = %L122
  %13 = getelementptr inbounds { ptr, ptr }, ptr %"gradient_buffer::Array", i64 0, i32 1
  %14 = load ptr, ptr %13, align 8
  %"gradient_buffer::Array.ref.mem.ptr_ptr" = getelementptr inbounds i8, ptr %14, i64 8
  %bitcast38 = load ptr, ptr %"gradient_buffer::Array.ref.mem.ptr_ptr", align 8
  %15 = getelementptr inbounds { ptr, ptr }, ptr %"logits::Array", i64 0, i32 1
  %16 = load ptr, ptr %15, align 8
  %"logits::Array.ref.mem.ptr_ptr" = getelementptr inbounds i8, ptr %16, i64 8
  %bitcast39 = load ptr, ptr %"logits::Array.ref.mem.ptr_ptr", align 8
  %.not422 = icmp eq ptr %bitcast38, %bitcast39
  br i1 %.not422, label %L157, label %L160

L157:                                             ; preds = %L155
  %17 = call [1 x ptr] @j_ArgumentError_4746(ptr nonnull @"jl_global#4747.jit")
  %gc_slot_addr_0 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %18 = extractvalue [1 x ptr] %17, 0
  store ptr %18, ptr %gc_slot_addr_0, align 8
  %ptls_field = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load = load ptr, ptr %ptls_field, align 8
  %"box::ArgumentError" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load, i32 360, i32 16, i64 138020090972368) #11
  %"box::ArgumentError.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError", i64 -1
  store atomic i64 138020090972368, ptr %"box::ArgumentError.tag_addr" unordered, align 8
  store ptr %18, ptr %"box::ArgumentError", align 8
  store ptr null, ptr %gc_slot_addr_0, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError")
  unreachable

L160:                                             ; preds = %L155
  %.not423 = icmp slt i64 %12, 1
  %memoryref_data80.pre661 = load ptr, ptr %"logits::Array", align 8
  br i1 %.not423, label %L240.preheader.split, label %L172.preheader

L172.preheader:                                   ; preds = %L160
  %min.iters.check = icmp ult i64 %12, 32
  br i1 %min.iters.check, label %scalar.ph, label %vector.ph

vector.ph:                                        ; preds = %L172.preheader
  %n.vec = and i64 %12, 9223372036854775776
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %vec.phi = phi <8 x i1> [ <i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true>, %vector.ph ], [ %32, %vector.body ]
  %vec.phi514 = phi <8 x i1> [ <i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true>, %vector.ph ], [ %33, %vector.body ]
  %vec.phi515 = phi <8 x i1> [ <i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true>, %vector.ph ], [ %34, %vector.body ]
  %vec.phi516 = phi <8 x i1> [ <i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true, i1 true>, %vector.ph ], [ %35, %vector.body ]
  %19 = shl i64 %index, 2
  %20 = getelementptr inbounds i8, ptr %memoryref_data80.pre661, i64 %19
  %21 = getelementptr inbounds float, ptr %20, i64 8
  %22 = getelementptr inbounds float, ptr %20, i64 16
  %23 = getelementptr inbounds float, ptr %20, i64 24
  %wide.load = load <8 x float>, ptr %20, align 4
  %wide.load517 = load <8 x float>, ptr %21, align 4
  %wide.load518 = load <8 x float>, ptr %22, align 4
  %wide.load519 = load <8 x float>, ptr %23, align 4
  %24 = fsub <8 x float> %wide.load, %wide.load
  %25 = fsub <8 x float> %wide.load517, %wide.load517
  %26 = fsub <8 x float> %wide.load518, %wide.load518
  %27 = fsub <8 x float> %wide.load519, %wide.load519
  %28 = fcmp ord <8 x float> %24, zeroinitializer
  %29 = fcmp ord <8 x float> %25, zeroinitializer
  %30 = fcmp ord <8 x float> %26, zeroinitializer
  %31 = fcmp ord <8 x float> %27, zeroinitializer
  %32 = and <8 x i1> %vec.phi, %28
  %33 = and <8 x i1> %vec.phi514, %29
  %34 = and <8 x i1> %vec.phi515, %30
  %35 = and <8 x i1> %vec.phi516, %31
  %index.next = add nuw i64 %index, 32
  %36 = icmp eq i64 %index.next, %n.vec
  br i1 %36, label %middle.block, label %vector.body

middle.block:                                     ; preds = %vector.body
  %bin.rdx = and <8 x i1> %33, %32
  %bin.rdx520 = and <8 x i1> %34, %bin.rdx
  %bin.rdx521 = and <8 x i1> %35, %bin.rdx520
  %37 = bitcast <8 x i1> %bin.rdx521 to i8
  %38 = icmp eq i8 %37, -1
  %cmp.n = icmp eq i64 %12, %n.vec
  br i1 %cmp.n, label %L222, label %scalar.ph

scalar.ph:                                        ; preds = %middle.block, %L172.preheader
  %bc.resume.val = phi i64 [ %n.vec, %middle.block ], [ 0, %L172.preheader ]
  %bc.merge.rdx = phi i1 [ %38, %middle.block ], [ true, %L172.preheader ]
  br label %L176

L176:                                             ; preds = %L176, %scalar.ph
  %value_phi45459 = phi i64 [ %bc.resume.val, %scalar.ph ], [ %43, %L176 ]
  %value_phi44458 = phi i1 [ %bc.merge.rdx, %scalar.ph ], [ %42, %L176 ]
  %memoryref_byteoffset52 = shl i64 %value_phi45459, 2
  %memoryref_data57 = getelementptr inbounds i8, ptr %memoryref_data80.pre661, i64 %memoryref_byteoffset52
  %39 = load float, ptr %memoryref_data57, align 4
  %40 = fsub float %39, %39
  %41 = fcmp ord float %40, 0.000000e+00
  %42 = and i1 %value_phi44458, %41
  %43 = add nuw nsw i64 %value_phi45459, 1
  %exitcond494.not = icmp eq i64 %12, %43
  br i1 %exitcond494.not, label %L222, label %L176

L222:                                             ; preds = %L176, %middle.block
  %.lcssa513 = phi i1 [ %38, %middle.block ], [ %42, %L176 ]
  br i1 %.lcssa513, label %L240.preheader.split, label %L1113

L240.preheader.split:                             ; preds = %L222, %L160, %L122.L240.preheader.split_crit_edge
  %memoryref_data80 = phi ptr [ %memoryref_data80.pre, %L122.L240.preheader.split_crit_edge ], [ %memoryref_data80.pre661, %L160 ], [ %memoryref_data80.pre661, %L222 ]
  %value_phi91 = call i64 @llvm.smax.i64(i64 %"logits::Array.size.sroa.0.0.copyload", i64 1)
  %44 = icmp eq i64 %"logits::Array.size.sroa.0.0.copyload", 1
  %invariant.gep464 = getelementptr i8, ptr %memoryref_data80, i64 -4
  %memoryref_data154 = load ptr, ptr %"gradient_buffer::Array", align 8
  %45 = shl i64 %12, 2
  %scevgep = getelementptr i8, ptr %memoryref_data154, i64 %45
  %scevgep560 = getelementptr i8, ptr %memoryref_data80, i64 %45
  %46 = add nsw i64 %value_phi91, -1
  br label %L240

L240:                                             ; preds = %L1021, %L240.preheader.split
  %value_phi67 = phi i64 [ %254, %L1021 ], [ 1, %L240.preheader.split ]
  %value_phi69 = phi double [ %235, %L1021 ], [ 0.000000e+00, %L240.preheader.split ]
  %47 = add nuw i64 %value_phi67, 4611686018427387903
  %48 = shl i64 %47, 2
  %memoryref_byteoffset83 = mul i64 %48, %"logits::Array.size.sroa.0.0.copyload"
  %memoryref_data88 = getelementptr inbounds i8, ptr %memoryref_data80, i64 %memoryref_byteoffset83
  %49 = load float, ptr %memoryref_data88, align 4
  %50 = add nsw i64 %value_phi67, -1
  %51 = mul i64 %"logits::Array.size.sroa.0.0.copyload", %50
  br i1 %44, label %L411, label %L321.preheader

L321.preheader:                                   ; preds = %L240
  %52 = mul i64 %"logits::Array.size.sroa.0.0.copyload", %47
  %min.iters.check579 = icmp slt i64 %"logits::Array.size.sroa.0.0.copyload", 33
  br i1 %min.iters.check579, label %scalar.ph578, label %vector.ph580

vector.ph580:                                     ; preds = %L321.preheader
  %n.vec582 = and i64 %46, -32
  %ind.end = or disjoint i64 %n.vec582, 2
  %minmax.ident.splatinsert = insertelement <8 x float> poison, float %49, i64 0
  %minmax.ident.splat = shufflevector <8 x float> %minmax.ident.splatinsert, <8 x float> poison, <8 x i32> zeroinitializer
  br label %vector.body585

vector.body585:                                   ; preds = %vector.body585, %vector.ph580
  %index586 = phi i64 [ 0, %vector.ph580 ], [ %index.next595, %vector.body585 ]
  %vec.phi587 = phi <8 x float> [ %minmax.ident.splat, %vector.ph580 ], [ %59, %vector.body585 ]
  %vec.phi588 = phi <8 x float> [ %minmax.ident.splat, %vector.ph580 ], [ %60, %vector.body585 ]
  %vec.phi589 = phi <8 x float> [ %minmax.ident.splat, %vector.ph580 ], [ %61, %vector.body585 ]
  %vec.phi590 = phi <8 x float> [ %minmax.ident.splat, %vector.ph580 ], [ %62, %vector.body585 ]
  %offset.idx = or disjoint i64 %index586, 2
  %53 = add i64 %52, %offset.idx
  %54 = shl i64 %53, 2
  %55 = getelementptr i8, ptr %invariant.gep464, i64 %54
  %56 = getelementptr float, ptr %55, i64 8
  %57 = getelementptr float, ptr %55, i64 16
  %58 = getelementptr float, ptr %55, i64 24
  %wide.load591 = load <8 x float>, ptr %55, align 4
  %wide.load592 = load <8 x float>, ptr %56, align 4
  %wide.load593 = load <8 x float>, ptr %57, align 4
  %wide.load594 = load <8 x float>, ptr %58, align 4
  %59 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load591, <8 x float> %vec.phi587)
  %60 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load592, <8 x float> %vec.phi588)
  %61 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load593, <8 x float> %vec.phi589)
  %62 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %wide.load594, <8 x float> %vec.phi590)
  %index.next595 = add nuw i64 %index586, 32
  %63 = icmp eq i64 %index.next595, %n.vec582
  br i1 %63, label %middle.block577, label %vector.body585

middle.block577:                                  ; preds = %vector.body585
  %rdx.minmax = call <8 x float> @llvm.maximum.v8f32(<8 x float> %59, <8 x float> %60)
  %rdx.minmax596 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %rdx.minmax, <8 x float> %61)
  %rdx.minmax597 = call <8 x float> @llvm.maximum.v8f32(<8 x float> %rdx.minmax596, <8 x float> %62)
  %64 = call float @llvm.vector.reduce.fmaximum.v8f32(<8 x float> %rdx.minmax597)
  %cmp.n584 = icmp eq i64 %46, %n.vec582
  br i1 %cmp.n584, label %L411, label %scalar.ph578

scalar.ph578:                                     ; preds = %middle.block577, %L321.preheader
  %bc.resume.val583 = phi i64 [ %ind.end, %middle.block577 ], [ 2, %L321.preheader ]
  %bc.merge.rdx598 = phi float [ %64, %middle.block577 ], [ %49, %L321.preheader ]
  br label %L321

L321:                                             ; preds = %L321, %scalar.ph578
  %value_phi95 = phi i64 [ %68, %L321 ], [ %bc.resume.val583, %scalar.ph578 ]
  %value_phi97 = phi float [ %67, %L321 ], [ %bc.merge.rdx598, %scalar.ph578 ]
  %65 = add i64 %52, %value_phi95
  %memoryref_offset110 = shl i64 %65, 2
  %gep465 = getelementptr i8, ptr %invariant.gep464, i64 %memoryref_offset110
  %66 = load float, ptr %gep465, align 4
  %67 = call float @llvm.maximum.f32(float %66, float %value_phi97)
  %.not426.not = icmp eq i64 %value_phi95, %value_phi91
  %68 = add nuw i64 %value_phi95, 1
  br i1 %.not426.not, label %L411, label %L321

L411:                                             ; preds = %L321, %middle.block577, %L240
  %value_phi120 = phi float [ %49, %L240 ], [ %64, %middle.block577 ], [ %67, %L321 ]
  %memoryref_offset127 = shl i64 %value_phi67, 2
  %gep467 = getelementptr i8, ptr %invariant.gep, i64 %memoryref_offset127
  %69 = load i32, ptr %gep467, align 4
  %70 = sext i32 %69 to i64
  %min.iters.check564 = icmp ult i64 %"logits::Array.size.sroa.0.0.copyload", 8
  br i1 %min.iters.check564, label %scalar.ph563, label %vector.memcheck

vector.memcheck:                                  ; preds = %L411
  %bound0 = icmp ult ptr %memoryref_data154, %scevgep560
  %bound1 = icmp ult ptr %memoryref_data80, %scevgep
  %found.conflict = and i1 %bound0, %bound1
  %.mask = and i64 %"logits::Array.size.sroa.0.0.copyload", 2305843009213693952
  %stride.check = icmp ne i64 %.mask, 0
  %71 = or i1 %found.conflict, %stride.check
  br i1 %71, label %scalar.ph563, label %vector.ph565

vector.ph565:                                     ; preds = %vector.memcheck
  %n.vec567 = and i64 %"logits::Array.size.sroa.0.0.copyload", 9223372036854775800
  %broadcast.splatinsert573 = insertelement <8 x float> poison, float %value_phi120, i64 0
  %broadcast.splat574 = shufflevector <8 x float> %broadcast.splatinsert573, <8 x float> poison, <8 x i32> zeroinitializer
  br label %vector.body570

vector.body570:                                   ; preds = %vector.body570, %vector.ph565
  %index571 = phi i64 [ 0, %vector.ph565 ], [ %index.next576, %vector.body570 ]
  %72 = add i64 %index571, %51
  %73 = shl i64 %72, 2
  %74 = getelementptr inbounds i8, ptr %memoryref_data80, i64 %73
  %wide.load572 = load <8 x float>, ptr %74, align 4
  %75 = fsub <8 x float> %wide.load572, %broadcast.splat574
  %76 = fmul <8 x float> %75, <float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000, float 0x3FF7154760000000>
  %77 = call <8 x float> @llvm.rint.v8f32(<8 x float> %76)
  %78 = fptosi <8 x float> %77 to <8 x i32>
  %79 = freeze <8 x i32> %78
  %80 = fmul contract <8 x float> %77, <float 0x3FE62E4000000000, float 0x3FE62E4000000000, float 0x3FE62E4000000000, float 0x3FE62E4000000000, float 0x3FE62E4000000000, float 0x3FE62E4000000000, float 0x3FE62E4000000000, float 0x3FE62E4000000000>
  %81 = fsub contract <8 x float> %75, %80
  %82 = fmul contract <8 x float> %77, <float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000, float 0x3EB7F7D1C0000000>
  %83 = fsub contract <8 x float> %81, %82
  %84 = fmul contract <8 x float> %83, <float 0x3F2A1D7140000000, float 0x3F2A1D7140000000, float 0x3F2A1D7140000000, float 0x3F2A1D7140000000, float 0x3F2A1D7140000000, float 0x3F2A1D7140000000, float 0x3F2A1D7140000000, float 0x3F2A1D7140000000>
  %85 = fadd contract <8 x float> %84, <float 0x3F56DA7560000000, float 0x3F56DA7560000000, float 0x3F56DA7560000000, float 0x3F56DA7560000000, float 0x3F56DA7560000000, float 0x3F56DA7560000000, float 0x3F56DA7560000000, float 0x3F56DA7560000000>
  %86 = fmul contract <8 x float> %83, %85
  %87 = fadd contract <8 x float> %86, <float 0x3F811105C0000000, float 0x3F811105C0000000, float 0x3F811105C0000000, float 0x3F811105C0000000, float 0x3F811105C0000000, float 0x3F811105C0000000, float 0x3F811105C0000000, float 0x3F811105C0000000>
  %88 = fmul contract <8 x float> %83, %87
  %89 = fadd contract <8 x float> %88, <float 0x3FA5554640000000, float 0x3FA5554640000000, float 0x3FA5554640000000, float 0x3FA5554640000000, float 0x3FA5554640000000, float 0x3FA5554640000000, float 0x3FA5554640000000, float 0x3FA5554640000000>
  %90 = fmul contract <8 x float> %83, %89
  %91 = fadd contract <8 x float> %90, <float 0x3FC5555560000000, float 0x3FC5555560000000, float 0x3FC5555560000000, float 0x3FC5555560000000, float 0x3FC5555560000000, float 0x3FC5555560000000, float 0x3FC5555560000000, float 0x3FC5555560000000>
  %92 = fmul contract <8 x float> %83, %91
  %93 = fadd contract <8 x float> %92, <float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01>
  %94 = fmul contract <8 x float> %83, %93
  %95 = fadd contract <8 x float> %94, <float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00>
  %96 = fmul contract <8 x float> %83, %95
  %97 = fadd contract <8 x float> %96, <float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 1.000000e+00>
  %98 = fcmp ule <8 x float> %75, <float 0x40562E4300000000, float 0x40562E4300000000, float 0x40562E4300000000, float 0x40562E4300000000, float 0x40562E4300000000, float 0x40562E4300000000, float 0x40562E4300000000, float 0x40562E4300000000>
  %99 = fcmp olt <8 x float> %75, <float 0xC059FE3680000000, float 0xC059FE3680000000, float 0xC059FE3680000000, float 0xC059FE3680000000, float 0xC059FE3680000000, float 0xC059FE3680000000, float 0xC059FE3680000000, float 0xC059FE3680000000>
  %100 = fcmp ugt <8 x float> %75, <float 0xC055D58A00000000, float 0xC055D58A00000000, float 0xC055D58A00000000, float 0xC055D58A00000000, float 0xC055D58A00000000, float 0xC055D58A00000000, float 0xC055D58A00000000, float 0xC055D58A00000000>
  %101 = fmul <8 x float> %97, <float 0x3E70000000000000, float 0x3E70000000000000, float 0x3E70000000000000, float 0x3E70000000000000, float 0x3E70000000000000, float 0x3E70000000000000, float 0x3E70000000000000, float 0x3E70000000000000>
  %102 = select <8 x i1> %100, <8 x float> %97, <8 x float> %101
  %103 = icmp eq <8 x i32> %79, <i32 128, i32 128, i32 128, i32 128, i32 128, i32 128, i32 128, i32 128>
  %104 = fmul <8 x float> %102, <float 2.000000e+00, float 2.000000e+00, float 2.000000e+00, float 2.000000e+00, float 2.000000e+00, float 2.000000e+00, float 2.000000e+00, float 2.000000e+00>
  %105 = select <8 x i1> %103, <8 x float> %104, <8 x float> %102
  %106 = select <8 x i1> %100, <8 x i32> <i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127>, <8 x i32> <i32 151, i32 151, i32 151, i32 151, i32 151, i32 151, i32 151, i32 151>
  %107 = add <8 x i32> %79, %106
  %108 = sext <8 x i1> %103 to <8 x i32>
  %109 = add <8 x i32> %107, %108
  %110 = shl <8 x i32> %109, <i32 23, i32 23, i32 23, i32 23, i32 23, i32 23, i32 23, i32 23>
  %111 = bitcast <8 x i32> %110 to <8 x float>
  %112 = fmul <8 x float> %105, %111
  %predphi = select <8 x i1> %99, <8 x float> zeroinitializer, <8 x float> %112
  %predphi575 = select <8 x i1> %98, <8 x float> %predphi, <8 x float> <float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000, float 0x7FF0000000000000>
  %113 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %73
  store <8 x float> %predphi575, ptr %113, align 4
  %index.next576 = add nuw i64 %index571, 8
  %114 = icmp eq i64 %index.next576, %n.vec567
  br i1 %114, label %middle.block562, label %vector.body570

middle.block562:                                  ; preds = %vector.body570
  %cmp.n569 = icmp eq i64 %"logits::Array.size.sroa.0.0.copyload", %n.vec567
  br i1 %cmp.n569, label %L588.preheader, label %scalar.ph563

scalar.ph563:                                     ; preds = %middle.block562, %vector.memcheck, %L411
  %bc.resume.val568 = phi i64 [ %n.vec567, %middle.block562 ], [ 0, %L411 ], [ 0, %vector.memcheck ]
  br label %L434

L434:                                             ; preds = %L561, %scalar.ph563
  %value_phi136460 = phi i64 [ %bc.resume.val568, %scalar.ph563 ], [ %147, %L561 ]
  %memoryref_offset143 = add i64 %value_phi136460, %51
  %memoryref_byteoffset144 = shl i64 %memoryref_offset143, 2
  %memoryref_data149 = getelementptr inbounds i8, ptr %memoryref_data80, i64 %memoryref_byteoffset144
  %115 = load float, ptr %memoryref_data149, align 4
  %116 = fsub float %115, %value_phi120
  %117 = fmul float %116, 0x3FF7154760000000
  %118 = call float @llvm.rint.f32(float %117)
  %119 = fptosi float %118 to i32
  %120 = freeze i32 %119
  %121 = fmul contract float %118, 0x3FE62E4000000000
  %122 = fsub contract float %116, %121
  %123 = fmul contract float %118, 0x3EB7F7D1C0000000
  %124 = fsub contract float %122, %123
  %125 = fmul contract float %124, 0x3F2A1D7140000000
  %126 = fadd contract float %125, 0x3F56DA7560000000
  %127 = fmul contract float %124, %126
  %128 = fadd contract float %127, 0x3F811105C0000000
  %129 = fmul contract float %124, %128
  %130 = fadd contract float %129, 0x3FA5554640000000
  %131 = fmul contract float %124, %130
  %132 = fadd contract float %131, 0x3FC5555560000000
  %133 = fmul contract float %124, %132
  %134 = fadd contract float %133, 5.000000e-01
  %135 = fmul contract float %124, %134
  %136 = fadd contract float %135, 1.000000e+00
  %137 = fmul contract float %124, %136
  %138 = fadd contract float %137, 1.000000e+00
  %139 = fcmp ule float %116, 0x40562E4300000000
  br i1 %139, label %L494, label %L561

L494:                                             ; preds = %L434
  %140 = fcmp uge float %116, 0xC059FE3680000000
  br i1 %140, label %L538, label %L561

L538:                                             ; preds = %L494
  %141 = fcmp ugt float %116, 0xC055D58A00000000
  %142 = fmul float %138, 0x3E70000000000000
  %value_phi166 = select i1 %141, float %138, float %142
  %.not429 = icmp eq i32 %120, 128
  %143 = fmul float %value_phi166, 2.000000e+00
  %value_phi168 = select i1 %.not429, float %143, float %value_phi166
  %value_phi165.v = select i1 %141, i32 127, i32 151
  %value_phi165 = add i32 %120, %value_phi165.v
  %144 = sext i1 %.not429 to i32
  %value_phi167 = add i32 %value_phi165, %144
  %145 = shl i32 %value_phi167, 23
  %bitcast_coercion171 = bitcast i32 %145 to float
  %146 = fmul float %value_phi168, %bitcast_coercion171
  br label %L561

L561:                                             ; preds = %L538, %L494, %L434
  %value_phi150 = phi float [ %146, %L538 ], [ 0x7FF0000000000000, %L434 ], [ 0.000000e+00, %L494 ]
  %memoryref_data162 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %memoryref_byteoffset144
  store float %value_phi150, ptr %memoryref_data162, align 4
  %147 = add nuw nsw i64 %value_phi136460, 1
  %exitcond495.not = icmp eq i64 %147, %"logits::Array.size.sroa.0.0.copyload"
  br i1 %exitcond495.not, label %L588.preheader, label %L434

L588.preheader:                                   ; preds = %L561, %middle.block562
  %min.iters.check539 = icmp ult i64 %"logits::Array.size.sroa.0.0.copyload", 16
  br i1 %min.iters.check539, label %scalar.ph538, label %vector.ph540

vector.ph540:                                     ; preds = %L588.preheader
  %n.vec542 = and i64 %"logits::Array.size.sroa.0.0.copyload", 9223372036854775792
  br label %vector.body545

vector.body545:                                   ; preds = %vector.body545, %vector.ph540
  %index546 = phi i64 [ 0, %vector.ph540 ], [ %index.next555, %vector.body545 ]
  %vec.phi547 = phi <4 x double> [ <double 0.000000e+00, double -0.000000e+00, double -0.000000e+00, double -0.000000e+00>, %vector.ph540 ], [ %158, %vector.body545 ]
  %vec.phi548 = phi <4 x double> [ <double -0.000000e+00, double -0.000000e+00, double -0.000000e+00, double -0.000000e+00>, %vector.ph540 ], [ %159, %vector.body545 ]
  %vec.phi549 = phi <4 x double> [ <double -0.000000e+00, double -0.000000e+00, double -0.000000e+00, double -0.000000e+00>, %vector.ph540 ], [ %160, %vector.body545 ]
  %vec.phi550 = phi <4 x double> [ <double -0.000000e+00, double -0.000000e+00, double -0.000000e+00, double -0.000000e+00>, %vector.ph540 ], [ %161, %vector.body545 ]
  %148 = add i64 %index546, %51
  %149 = shl i64 %148, 2
  %150 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %149
  %151 = getelementptr inbounds float, ptr %150, i64 4
  %152 = getelementptr inbounds float, ptr %150, i64 8
  %153 = getelementptr inbounds float, ptr %150, i64 12
  %wide.load551 = load <4 x float>, ptr %150, align 4
  %wide.load552 = load <4 x float>, ptr %151, align 4
  %wide.load553 = load <4 x float>, ptr %152, align 4
  %wide.load554 = load <4 x float>, ptr %153, align 4
  %154 = fpext <4 x float> %wide.load551 to <4 x double>
  %155 = fpext <4 x float> %wide.load552 to <4 x double>
  %156 = fpext <4 x float> %wide.load553 to <4 x double>
  %157 = fpext <4 x float> %wide.load554 to <4 x double>
  %158 = fadd reassoc contract <4 x double> %vec.phi547, %154
  %159 = fadd reassoc contract <4 x double> %vec.phi548, %155
  %160 = fadd reassoc contract <4 x double> %vec.phi549, %156
  %161 = fadd reassoc contract <4 x double> %vec.phi550, %157
  %index.next555 = add nuw i64 %index546, 16
  %162 = icmp eq i64 %index.next555, %n.vec542
  br i1 %162, label %middle.block537, label %vector.body545

middle.block537:                                  ; preds = %vector.body545
  %bin.rdx556 = fadd reassoc contract <4 x double> %159, %158
  %bin.rdx557 = fadd reassoc contract <4 x double> %160, %bin.rdx556
  %bin.rdx558 = fadd reassoc contract <4 x double> %161, %bin.rdx557
  %163 = call reassoc contract double @llvm.vector.reduce.fadd.v4f64(double -0.000000e+00, <4 x double> %bin.rdx558)
  %cmp.n544 = icmp eq i64 %"logits::Array.size.sroa.0.0.copyload", %n.vec542
  br i1 %cmp.n544, label %L636, label %scalar.ph538

scalar.ph538:                                     ; preds = %middle.block537, %L588.preheader
  %bc.resume.val543 = phi i64 [ %n.vec542, %middle.block537 ], [ 0, %L588.preheader ]
  %bc.merge.rdx559 = phi double [ %163, %middle.block537 ], [ 0.000000e+00, %L588.preheader ]
  br label %L588

L588:                                             ; preds = %L588, %scalar.ph538
  %value_phi179462 = phi i64 [ %167, %L588 ], [ %bc.resume.val543, %scalar.ph538 ]
  %value_phi178461 = phi double [ %166, %L588 ], [ %bc.merge.rdx559, %scalar.ph538 ]
  %memoryref_offset186 = add i64 %value_phi179462, %51
  %memoryref_byteoffset187 = shl i64 %memoryref_offset186, 2
  %memoryref_data192 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %memoryref_byteoffset187
  %164 = load float, ptr %memoryref_data192, align 4
  %165 = fpext float %164 to double
  %166 = fadd reassoc contract double %value_phi178461, %165
  %167 = add nuw nsw i64 %value_phi179462, 1
  %exitcond496.not = icmp eq i64 %167, %"logits::Array.size.sroa.0.0.copyload"
  br i1 %exitcond496.not, label %L636, label %L588

L636:                                             ; preds = %L588, %middle.block537
  %.lcssa510 = phi double [ %163, %middle.block537 ], [ %166, %L588 ]
  %168 = fcmp ule double %.lcssa510, 0.000000e+00
  br i1 %168, label %L771, label %L639

L639:                                             ; preds = %L636
  %169 = fcmp une double %.lcssa510, 0x7FF0000000000000
  br i1 %169, label %L642, label %L861.preheader

L642:                                             ; preds = %L639
  %170 = fcmp ule double %.lcssa510, 0x3FEE0FABFBC702A3
  %171 = fcmp uge double %.lcssa510, 0x3FF1082B577D34EE
  %narrow.not434 = or i1 %170, %171
  br i1 %narrow.not434, label %L706, label %L687

L687:                                             ; preds = %L642
  %172 = fadd double %.lcssa510, -1.000000e+00
  %173 = fadd double %172, 2.000000e+00
  %174 = fdiv double 1.000000e+00, %173
  %175 = fmul double %172, 2.000000e+00
  %176 = fmul double %175, %174
  %177 = fmul double %176, %176
  %178 = fmul contract double %177, 0x3F3C8034C85DFFF0
  %179 = fadd contract double %178, 0x3F62492307F1519F
  %180 = fmul contract double %177, %179
  %181 = fadd contract double %180, 0x3F89999999BAC6D4
  %182 = fmul contract double %177, %181
  %183 = fadd contract double %182, 0x3FB55555555554E6
  %184 = fmul double %176, %177
  %185 = fmul double %184, %183
  %186 = fsub double %172, %176
  %187 = fmul double %186, 2.000000e+00
  %188 = fneg double %176
  %189 = call double @llvm.fma.f64(double %188, double %172, double %187)
  %190 = call double @llvm.fma.f64(double %189, double %174, double %185)
  %191 = call double @llvm.fma.f64(double %176, double 0.000000e+00, double %190)
  %192 = fadd double %176, %191
  br label %L861.preheader

L706:                                             ; preds = %L642
  %bitcast_coercion316 = bitcast double %.lcssa510 to i64
  %193 = lshr i64 %bitcast_coercion316, 52
  %194 = and i64 %193, 2047
  %.not435 = icmp eq i64 %194, 0
  br i1 %.not435, label %L722, label %L764

L722:                                             ; preds = %L706
  %195 = fmul double %.lcssa510, 0x4350000000000000
  %bitcast_coercion318 = bitcast double %195 to i64
  %196 = lshr i64 %bitcast_coercion318, 52
  %197 = and i64 %196, 2047
  %198 = add nsw i64 %197, -54
  br label %L764

L764:                                             ; preds = %L722, %L706
  %value_phi321 = phi i64 [ %198, %L722 ], [ %194, %L706 ]
  %value_phi322 = phi i64 [ %bitcast_coercion318, %L722 ], [ %bitcast_coercion316, %L706 ]
  %199 = add nsw i64 %value_phi321, -1023
  %200 = and i64 %value_phi322, 4503599627370495
  %201 = or disjoint i64 %200, 4607182418800017408
  %bitcast_coercion323 = bitcast i64 %201 to double
  %202 = sitofp i64 %199 to double
  %203 = fadd double %bitcast_coercion323, 0x42C0000000000000
  %204 = fadd double %203, 0xC2C0000000000000
  %205 = fmul double %204, 1.280000e+02
  %206 = fptosi double %205 to i64
  %207 = freeze i64 %206
  %208 = getelementptr [2 x double], ptr @"_j_const#2", i64 %207
  %209 = getelementptr [2 x double], ptr %208, i64 -128
  %210 = fmul double %202, 0x3FE62E42FEFA4000
  %.unbox = load double, ptr %209, align 8
  %211 = fadd double %.unbox, %210
  %212 = fmul double %211, 0.000000e+00
  %213 = fsub double %bitcast_coercion323, %204
  %214 = fmul double %213, 2.000000e+00
  %215 = fadd double %204, %bitcast_coercion323
  %216 = fdiv double %214, %215
  %217 = fmul double %216, %216
  %218 = fmul double %216, %217
  %219 = fmul contract double %217, 0x3F8999A0BC712416
  %220 = fadd contract double %219, 0x3FB5555555550286
  %221 = fmul double %218, %220
  %222 = fmul double %202, 0x3D48432A1B0E2634
  %"[2]_ptr" = getelementptr [2 x double], ptr %208, i64 -128, i64 1
  %"[2]_ptr.unbox" = load double, ptr %"[2]_ptr", align 8
  %223 = fsub double %"[2]_ptr.unbox", %222
  %224 = fadd double %223, %221
  %225 = fadd double %216, %224
  %226 = fadd double %212, %225
  %227 = fadd double %211, %226
  br label %L861.preheader

L771:                                             ; preds = %L636
  %228 = fcmp une double %.lcssa510, 0.000000e+00
  br i1 %228, label %L774, label %L861.preheader

L774:                                             ; preds = %L771
  %229 = fcmp uno double %.lcssa510, 0.000000e+00
  br i1 %229, label %L861.preheader, label %L777

L777:                                             ; preds = %L774
  call void @j_throw_complex_domainerror_4758(ptr nonnull @"jl_sym#log#4759.jit", double %.lcssa510) #6
  unreachable

L861.preheader:                                   ; preds = %L774, %L771, %L764, %L687, %L639
  %value_phi196451 = phi double [ 0x7FF0000000000000, %L639 ], [ %.lcssa510, %L687 ], [ %.lcssa510, %L764 ], [ %.lcssa510, %L771 ], [ %.lcssa510, %L774 ]
  %value_phi197 = phi double [ 0x7FF0000000000000, %L639 ], [ %192, %L687 ], [ %227, %L764 ], [ 0xFFF0000000000000, %L771 ], [ 0x7FF8000000000000, %L774 ]
  %230 = mul i64 %"logits::Array.size.sroa.0.0.copyload", %47
  %memoryref_offset210 = add i64 %230, %70
  %memoryref_byteoffset211 = shl i64 %memoryref_offset210, 2
  %memoryref_data216 = getelementptr inbounds i8, ptr %memoryref_data80, i64 %memoryref_byteoffset211
  %231 = load float, ptr %memoryref_data216, align 4
  %232 = fsub float %231, %value_phi120
  %233 = fpext float %232 to double
  %234 = fsub double %value_phi197, %233
  %235 = fadd double %value_phi69, %234
  %236 = fdiv double 1.000000e+00, %value_phi196451
  %237 = fptrunc double %236 to float
  %min.iters.check524 = icmp ult i64 %"logits::Array.size.sroa.0.0.copyload", 32
  br i1 %min.iters.check524, label %scalar.ph523, label %vector.ph525

vector.ph525:                                     ; preds = %L861.preheader
  %n.vec527 = and i64 %"logits::Array.size.sroa.0.0.copyload", 9223372036854775776
  %broadcast.splatinsert = insertelement <8 x float> poison, float %237, i64 0
  %broadcast.splat = shufflevector <8 x float> %broadcast.splatinsert, <8 x float> poison, <8 x i32> zeroinitializer
  br label %vector.body530

vector.body530:                                   ; preds = %vector.body530, %vector.ph525
  %index531 = phi i64 [ 0, %vector.ph525 ], [ %index.next536, %vector.body530 ]
  %238 = add i64 %230, %index531
  %239 = shl i64 %238, 2
  %240 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %239
  %241 = getelementptr inbounds float, ptr %240, i64 8
  %242 = getelementptr inbounds float, ptr %240, i64 16
  %243 = getelementptr inbounds float, ptr %240, i64 24
  %wide.load532 = load <8 x float>, ptr %240, align 4
  %wide.load533 = load <8 x float>, ptr %241, align 4
  %wide.load534 = load <8 x float>, ptr %242, align 4
  %wide.load535 = load <8 x float>, ptr %243, align 4
  %244 = fmul <8 x float> %wide.load532, %broadcast.splat
  %245 = fmul <8 x float> %wide.load533, %broadcast.splat
  %246 = fmul <8 x float> %wide.load534, %broadcast.splat
  %247 = fmul <8 x float> %wide.load535, %broadcast.splat
  store <8 x float> %244, ptr %240, align 4
  store <8 x float> %245, ptr %241, align 4
  store <8 x float> %246, ptr %242, align 4
  store <8 x float> %247, ptr %243, align 4
  %index.next536 = add nuw i64 %index531, 32
  %248 = icmp eq i64 %index.next536, %n.vec527
  br i1 %248, label %middle.block522, label %vector.body530

middle.block522:                                  ; preds = %vector.body530
  %cmp.n529 = icmp eq i64 %"logits::Array.size.sroa.0.0.copyload", %n.vec527
  br i1 %cmp.n529, label %L1021, label %scalar.ph523

scalar.ph523:                                     ; preds = %middle.block522, %L861.preheader
  %bc.resume.val528 = phi i64 [ %n.vec527, %middle.block522 ], [ 0, %L861.preheader ]
  br label %L864

L864:                                             ; preds = %L864, %scalar.ph523
  %value_phi220463 = phi i64 [ %bc.resume.val528, %scalar.ph523 ], [ %251, %L864 ]
  %memoryref_offset234 = add i64 %230, %value_phi220463
  %memoryref_byteoffset235 = shl i64 %memoryref_offset234, 2
  %memoryref_data240 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %memoryref_byteoffset235
  %249 = load float, ptr %memoryref_data240, align 4
  %250 = fmul float %249, %237
  store float %250, ptr %memoryref_data240, align 4
  %251 = add nuw nsw i64 %value_phi220463, 1
  %exitcond497.not = icmp eq i64 %251, %"logits::Array.size.sroa.0.0.copyload"
  br i1 %exitcond497.not, label %L1021, label %L864

L1021:                                            ; preds = %L864, %middle.block522
  %memoryref_data281 = getelementptr inbounds i8, ptr %memoryref_data154, i64 %memoryref_byteoffset211
  %252 = load float, ptr %memoryref_data281, align 4
  %253 = fadd float %252, -1.000000e+00
  store float %253, ptr %memoryref_data281, align 4
  %.not438.not = icmp eq i64 %value_phi67, %"logits::Array.size.sroa.8.0.copyload"
  %254 = add nuw i64 %value_phi67, 1
  br i1 %.not438.not, label %L1108, label %L240

L1108:                                            ; preds = %L1021
  %255 = sitofp i64 %"logits::Array.size.sroa.8.0.copyload" to double
  %256 = fdiv double %235, %255
  %frame.prev660 = load ptr, ptr %frame.prev, align 8
  store ptr %frame.prev660, ptr %tls_pgcstack, align 8
  ret double %256

L1113:                                            ; preds = %L222
  %257 = call [1 x ptr] @j_ArgumentError_4746(ptr nonnull @"jl_global#4761.jit")
  %gc_slot_addr_0616 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %258 = extractvalue [1 x ptr] %257, 0
  store ptr %258, ptr %gc_slot_addr_0616, align 8
  %ptls_field637 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load638 = load ptr, ptr %ptls_field637, align 8
  %"box::ArgumentError338" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load638, i32 360, i32 16, i64 138020090972368) #11
  %"box::ArgumentError338.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError338", i64 -1
  store atomic i64 138020090972368, ptr %"box::ArgumentError338.tag_addr" unordered, align 8
  store ptr %258, ptr %"box::ArgumentError338", align 8
  store ptr null, ptr %gc_slot_addr_0616, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError338")
  unreachable

L1116:                                            ; preds = %L110, %L68
  %259 = call [1 x ptr] @j_ArgumentError_4746(ptr nonnull @"jl_global#4762.jit")
  %gc_slot_addr_0618 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %260 = extractvalue [1 x ptr] %259, 0
  store ptr %260, ptr %gc_slot_addr_0618, align 8
  %ptls_field641 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load642 = load ptr, ptr %ptls_field641, align 8
  %"box::ArgumentError344" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load642, i32 360, i32 16, i64 138020090972368) #11
  %"box::ArgumentError344.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError344", i64 -1
  store atomic i64 138020090972368, ptr %"box::ArgumentError344.tag_addr" unordered, align 8
  store ptr %260, ptr %"box::ArgumentError344", align 8
  store ptr null, ptr %gc_slot_addr_0618, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError344")
  unreachable

L1119:                                            ; preds = %L28
  %261 = call [1 x ptr] @j_DimensionMismatch_4763(ptr nonnull @"jl_global#4764.jit")
  %gc_slot_addr_0620 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %262 = extractvalue [1 x ptr] %261, 0
  store ptr %262, ptr %gc_slot_addr_0620, align 8
  %ptls_field645 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load646 = load ptr, ptr %ptls_field645, align 8
  %"box::DimensionMismatch" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load646, i32 360, i32 16, i64 138020006798480) #11
  %"box::DimensionMismatch.tag_addr" = getelementptr inbounds i64, ptr %"box::DimensionMismatch", i64 -1
  store atomic i64 138020006798480, ptr %"box::DimensionMismatch.tag_addr" unordered, align 8
  store ptr %262, ptr %"box::DimensionMismatch", align 8
  store ptr null, ptr %gc_slot_addr_0620, align 8
  call void @ijl_throw(ptr nonnull %"box::DimensionMismatch")
  unreachable

L1122:                                            ; preds = %L9
  %263 = call [1 x ptr] @j_DimensionMismatch_4763(ptr nonnull @"jl_global#4766.jit")
  %gc_slot_addr_0622 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %264 = extractvalue [1 x ptr] %263, 0
  store ptr %264, ptr %gc_slot_addr_0622, align 8
  %ptls_field649 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load650 = load ptr, ptr %ptls_field649, align 8
  %"box::DimensionMismatch357" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load650, i32 360, i32 16, i64 138020006798480) #11
  %"box::DimensionMismatch357.tag_addr" = getelementptr inbounds i64, ptr %"box::DimensionMismatch357", i64 -1
  store atomic i64 138020006798480, ptr %"box::DimensionMismatch357.tag_addr" unordered, align 8
  store ptr %264, ptr %"box::DimensionMismatch357", align 8
  store ptr null, ptr %gc_slot_addr_0622, align 8
  call void @ijl_throw(ptr nonnull %"box::DimensionMismatch357")
  unreachable

L1125:                                            ; preds = %L6
  %265 = call [1 x ptr] @j_ArgumentError_4746(ptr nonnull @"jl_global#4767.jit")
  %gc_slot_addr_0624 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %266 = extractvalue [1 x ptr] %265, 0
  store ptr %266, ptr %gc_slot_addr_0624, align 8
  %ptls_field653 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load654 = load ptr, ptr %ptls_field653, align 8
  %"box::ArgumentError365" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load654, i32 360, i32 16, i64 138020090972368) #11
  %"box::ArgumentError365.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError365", i64 -1
  store atomic i64 138020090972368, ptr %"box::ArgumentError365.tag_addr" unordered, align 8
  store ptr %266, ptr %"box::ArgumentError365", align 8
  store ptr null, ptr %gc_slot_addr_0624, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError365")
  unreachable

L1128:                                            ; preds = %top
  %267 = call [1 x ptr] @j_ArgumentError_4746(ptr nonnull @"jl_global#4768.jit")
  %gc_slot_addr_0626 = getelementptr inbounds ptr, ptr %gcframe1, i64 2
  %268 = extractvalue [1 x ptr] %267, 0
  store ptr %268, ptr %gc_slot_addr_0626, align 8
  %ptls_field657 = getelementptr inbounds i8, ptr %tls_pgcstack, i64 16
  %ptls_load658 = load ptr, ptr %ptls_field657, align 8
  %"box::ArgumentError371" = call noalias nonnull align 8 dereferenceable(16) ptr @ijl_gc_small_alloc(ptr %ptls_load658, i32 360, i32 16, i64 138020090972368) #11
  %"box::ArgumentError371.tag_addr" = getelementptr inbounds i64, ptr %"box::ArgumentError371", i64 -1
  store atomic i64 138020090972368, ptr %"box::ArgumentError371.tag_addr" unordered, align 8
  store ptr %268, ptr %"box::ArgumentError371", align 8
  store ptr null, ptr %gc_slot_addr_0626, align 8
  call void @ijl_throw(ptr nonnull %"box::ArgumentError371")
  unreachable
}
