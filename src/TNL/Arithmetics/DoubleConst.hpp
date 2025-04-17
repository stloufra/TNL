// SPDX-FileComment: This file is part of TNL - Template Numerical Library (https://tnl-project.org/)
// SPDX-License-Identifier: MIT

/***
 * Authors:
 * Oberhuber Tomas, tomas.oberhuber@fjfi.cvut.cz
 * Stloukal Frantisek, fstlouka@cern.ch
 */

#ifndef DOUBLECONST_H
#define DOUBLECONST_H

#pragma once

#include "Double.h"
#include <TNL/Assert.h>

namespace TNL::Arithmetics
{
   template< typename T >
   __host__ __device__ constexpr T Double< T >::getNaN()
   {
      return std::numeric_limits<T>::quiet_NaN();
   }

   template< typename T >
   __host__ __device__ constexpr T Double< T >::getInf()
   {
      return std::numeric_limits<T>::infinity();
   }

   template< typename T >
   __host__ __device__  constexpr Double<T> Double< T >::_e()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<double>(2.718281828459045091e+00,1.445646891729250158e-16);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<float>(2.71828174591064453e+00f, 8.25484036681700672e-08f);
      }

      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__  constexpr T  Double< T >::_eps()
   {

      if constexpr ( std::is_same<T, double>::value )
      {
        return 4.93038065763132e-32; //2^-104
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return 1.42108547152020e-14f; //2^-46
      }
     return std::numeric_limits<T>::quiet_NaN();
   }

  template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_log2()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(6.931471805599452862e-01, 2.319046813846299558e-17);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<T>(6.93147182464599609e-01f, -1.90465421212593355e-09f);
      }
      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_log10()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(2.302585092994045901e+00,-2.170756223382249351e-16);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<T>(2.30258512496948e+00f, -3.19754356326030e-08f);
      }
      return Double<T>::_nan();
   }

//--------------------------- PI ---------------------------

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_2pi()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(6.283185307179586232e+00,2.449293598294706414e-16);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<T>(6.2831854820e+00f, -1.7484555315e-07f);
      }
      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_pi2()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(1.570796326794896558e+00,6.123233995736766036e-17);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<T>(1.5707963705e+00f, -4.3711388287e-08f);
      }
      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_pi16()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(1.963495408493620697e-01,7.654042494670957545e-18);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<T> (1.9634954631e-01f, -5.4639235358e-09f );
      }
      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_pi()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(3.141592653589793116e+00, 1.224646799147353207e-16);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
         return Double<T> (3.1415927410e+00f, -8.7422776573e-08f);
      }
      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_pi4()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
        return Double<T>(7.853981633974482790e-01,3.061616997868383018e-17);
      }
      else if constexpr ( std::is_same<T, float>::value ) {
         return Double<T> (7.8539818525e-01f, -2.1855694143e-08f);
      }
      return Double<T>::_nan();
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_3pi4()
   {
      if constexpr ( std::is_same<T, double>::value )
      {
         return Double<T>(2.356194490192344837e+00,9.1848509936051484375e-17);
      }
      else if constexpr ( std::is_same<T, float>::value ) {
         return Double<T> (2.3561944962e+00f, -5.9624403193e-09f );
      }
      return Double<T>::_nan();
   }


     template< typename T>
   __host__ __device__
    constexpr Double<T> Double< T >::sin_table(const int idx)
   {
          TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T>::sin_table() at index lower than 0.");
     TNL_ASSERT_LE( idx, 4, "Can't access element of TNL::Double<T>::sin_table() at index higher than its size-1.");

     if constexpr ( std::is_same<T, double>::value )
      {
        constexpr double sin_tab[4][2] = {
           {1.950903220161282758e-01, -7.991079068461731263e-18},
           {3.826834323650897818e-01, -1.005077269646158761e-17},
           {5.555702330196021776e-01,  4.709410940561676821e-17},
           {7.071067811865475727e-01, -4.833646656726456726e-17}
         };

        return Double<double> (sin_tab[idx][0], sin_tab[idx][1]);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
        constexpr float sin_tab[4][2] = {
            { 1.9509032369e-01f, -1.6704714279e-09f },
            { 3.8268342614e-01f, 6.2233507236e-09f },
            { 5.5557024479e-01f, -1.1769521358e-08f },
            { 7.0710676908e-01f, 1.2101617486e-08f }};

        return Double<float> (sin_tab[idx][0], sin_tab[idx][1]);
      }
      return Double<T>::_nan();
   };

template< typename T>
   __host__ __device__
    constexpr Double<T> Double< T >::cos_table(const int idx)
   {

     TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T>::cos_table() at index lower than 0.");
     TNL_ASSERT_LE( idx, 4, "Can't access element of TNL::Double<T>::cos_table() at index higher than its size-1.");

     if constexpr ( std::is_same<T, double>::value )
      {
        constexpr double cos_tab[4][2] = {
           {1.950903220161282758e-01, -7.991079068461731263e-18},
           {3.826834323650897818e-01, -1.005077269646158761e-17},
           {5.555702330196021776e-01,  4.709410940561676821e-17},
           {7.071067811865475727e-01, -4.833646656726456726e-17}
         };

        return Double<double> (cos_tab[idx][0], cos_tab[idx][1]);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
        constexpr float cos_tab[4][2] = {
            { 1.9509032369e-01f, -1.6704714279e-09f },
            { 3.8268342614e-01f, 6.2233507236e-09f },
            { 5.5557024479e-01f, -1.1769521358e-08f },
            { 7.0710676908e-01f, 1.2101617486e-08f }};

        return Double<float> (cos_tab[idx][0], cos_tab[idx][1]);
      }
      return Double<T>::_nan();
   };

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_nan()
   {
      return Double<T>(Double< T >::getNaN(), Double< T >::getNaN());
   }

   template< typename T >
   __host__ __device__ constexpr Double<T>  Double< T >::_inf()
   {
      return Double<T>(Double< T >::getInf(), Double< T >::getInf());
   }

   template< typename T>
   __host__ __device__
    constexpr Double<T> Double< T >::_inv_factor(const int idx)
   {
      constexpr int nInvFact = 15;

     TNL_ASSERT_GE( idx, 0, "Can't access element of TNL::Double<T>::_inv_fact() at index lower than 0.");
     TNL_ASSERT_LE( idx, nInvFact, "Can't access element of TNL::Double<T>::_inv_fact() at index higher than its size-1.");

     if constexpr ( std::is_same<T, double>::value )
      {
        constexpr double invFac[nInvFact][2] = {{ 1.66666666666666657e-01,  9.25185853854297066e-18},
                                                 { 4.16666666666666644e-02,  2.31296463463574266e-18},
                                                 { 8.33333333333333322e-03,  1.15648231731787138e-19},
                                                 { 1.38888888888888894e-03, -5.30054395437357706e-20},
                                                 { 1.98412698412698413e-04,  1.72095582934207053e-22},
                                                 { 2.48015873015873016e-05,  2.15119478667758816e-23},
                                                 { 2.75573192239858925e-06, -1.85839327404647208e-22},
                                                 { 2.75573192239858883e-07,  2.37677146222502973e-23},
                                                 { 2.50521083854417202e-08, -1.44881407093591197e-24},
                                                 { 2.08767569878681002e-09, -1.20734505911325997e-25},
                                                 { 1.60590438368216133e-10,  1.25852945887520981e-26},
                                                 { 1.14707455977297245e-11,  2.06555127528307454e-28},
                                                 { 7.64716373181981641e-13,  7.03872877733453001e-30},
                                                 { 4.77947733238738525e-14,  4.39920548583408126e-31},
                                                 { 2.81145725434552060e-15,  1.65088427308614326e-31}};

        return Double<double> (invFac[idx][0], invFac[idx][1]);
      }
      else if constexpr ( std::is_same<T, float>::value )
      {
        constexpr float invFac[nInvFact][2] = { {1.6666667163e-01f, -4.9670538793e-09f},
                                                   {4.1666667908e-02f, -1.2417634698e-09f},
                                                   {8.3333328366e-03f, 4.9670539903e-10f},
                                                   {1.3888889225e-03f, -3.3631094437e-11f},
                                                   {1.9841270114e-04f, -2.7255968749e-12f},
                                                   {2.4801587642e-05f, -3.4069960937e-13f},
                                                   {2.7557318845e-06f, 3.7935712243e-14f},
                                                   {2.7557319981e-07f, -7.5751122091e-15f},
                                                   {2.5052107944e-08f, 4.4176230446e-16f},
                                                   {2.0876758100e-09f, -1.1121620683e-16f},
                                                   {1.6059042984e-10f, 8.5252608827e-18f},
                                                   {1.1470745361e-11f, 2.3722076892e-19f},
                                                   {7.6471636098e-13f, 1.2200710471e-20f},
                                                   {4.7794772561e-14f, 7.6254440445e-22f},
                                                   {2.8114573590e-15f, -1.0462084740e-22f}};

        return Double<float> (invFac[idx][0], invFac[idx][1]);
      }
      return Double::_nan();
   };

}
#endif //DOUBLECONST_H
